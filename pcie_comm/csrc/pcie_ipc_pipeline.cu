// TP4 CE butterfly. IPC slabs hold payloads and CE doorbells.
#include "pcie_comm/comm/pcie_ipc_grant.cuh"
#include "pcie_comm/comm/pcie_ipc_partition.cuh"
#include "tvm_ffi_utils.h"
#include <tvm/ffi/container/array.h>
#include <tvm/ffi/string.h>
#include <cuda.h>
#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace pipeipc_ce {
namespace pipeipc = ::pipeipc_ce;
namespace ipc = pcie_comm::comm::pcie_ipc;
using tvm::ffi::Array;
using tvm::ffi::String;
constexpr int SLOT_BYTES = 128, RANK_SLOTS = 1, MAX_STEPS = 8;
constexpr size_t CE_FLAG_OFFSET = SLOT_BYTES;
constexpr size_t META_BYTES = CE_FLAG_OFFSET + MAX_STEPS * SLOT_BYTES;
static_assert(MAX_STEPS * sizeof(uint32_t) <= SLOT_BYTES);

inline void ck(cudaError_t e) {
  if (e != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(e));
}

inline void require(bool b, const char* message) {
  if (!b)
    throw std::invalid_argument(message);
}

struct Flags {
  char* base;
  int world;

  __host__ __device__ int32_t* at(int rank, int slot) const {
    return reinterpret_cast<int32_t*>(base + (rank * RANK_SLOTS + slot) * SLOT_BYTES);
  }

  __host__ __device__ int32_t* error() const {
    return at(world, 0);
  }
};

__device__ void fatal_if(Flags f) {
  if (ipc::load_acquire_i32(f.error()))
    asm volatile("trap;");
}

__global__ void wait_clear(uint32_t* flag, Flags f) {
  auto* word = reinterpret_cast<int32_t*>(flag);
  unsigned spins = 0;
  while (ipc::load_acquire_i32(word) != 1) {
    if ((++spins & 255u) == 0)
      fatal_if(f);
    __nanosleep(100);
  }
  ipc::store_release_i32(word, 0);
}

__global__ void begin_call(Flags flags, uint32_t* epoch, int rank) {
  ipc::grant_peers(flags, epoch, rank);
}

template <typename T>
__global__ void add_segments(char* dst, const char* a, const char* b, size_t bytes, int segments,
                             size_t stride) {
  size_t packs = bytes / 16, total = packs * segments;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < total;
       i += gridDim.x * (size_t)blockDim.x) {
    size_t off = (i / packs) * stride + (i % packs) * 16;
    uint4 av;
    if ((reinterpret_cast<uintptr_t>(a) & 15u) == 0)
      av = *reinterpret_cast<const uint4*>(a + off);
    else {
      // Contiguous Torch views may start at a two-byte storage offset.
      auto* lanes = reinterpret_cast<uint16_t*>(&av);
      for (int j = 0; j < 8; ++j)
        lanes[j] = reinterpret_cast<const uint16_t*>(a + off)[j];
    }
    *reinterpret_cast<uint4*>(dst + off) =
        ipc::packed_add_u4<T>(av, *reinterpret_cast<const uint4*>(b + off));
  }
}

template <typename T>
__global__ void reduce_to_output(char* shared_dst, char* output, const char* a, const char* b,
                                 size_t bytes) {
  // Keep an IPC-readable owner quarter for the gather, and materialize the
  // owner's caller-owned output in the same pass. Output views need not be
  // 16-byte aligned, even though the internal IPC slab always is.
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < bytes / 16;
       i += gridDim.x * (size_t)blockDim.x) {
    uint4 v = ipc::packed_add_u4<T>(reinterpret_cast<const uint4*>(a)[i],
                                    reinterpret_cast<const uint4*>(b)[i]);
    reinterpret_cast<uint4*>(shared_dst)[i] = v;
    if ((reinterpret_cast<uintptr_t>(output) & 15u) == 0)
      reinterpret_cast<uint4*>(output)[i] = v;
    else {
      const auto* lanes = reinterpret_cast<const uint16_t*>(&v);
#pragma unroll
      for (int j = 0; j < 8; ++j)
        reinterpret_cast<uint16_t*>(output + i * 16)[j] = lanes[j];
    }
  }
}

__global__ void copy_output(char* output, const char* input, size_t bytes, int segments,
                            size_t stride) {
  size_t packs = bytes / 16;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < packs * segments;
       i += gridDim.x * (size_t)blockDim.x) {
    size_t off = (i / packs) * stride + (i % packs) * 16;
    uint4 v = *reinterpret_cast<const uint4*>(input + off);
    if ((reinterpret_cast<uintptr_t>(output) & 15u) == 0)
      *reinterpret_cast<uint4*>(output + off) = v;
    else {
      const auto* lanes = reinterpret_cast<const uint16_t*>(&v);
#pragma unroll
      for (int j = 0; j < 8; ++j)
        reinterpret_cast<uint16_t*>(output + off)[j] = lanes[j];
    }
  }
}

struct Handle {
  int rank = 0, world = 0, device = 0, fd = -1;
  size_t capacity = 0, flag_bytes = 0;
  char *slab[4]{}, *mapping = nullptr;
  bool pinned = false;
  Flags flags{};
  cudaStream_t copy{};
  cudaEvent_t fork{}, copy_done{}, ready[MAX_STEPS]{};

  char* acc() const {
    return slab[rank];
  }

  char* out(int r) const {
    return slab[r] + capacity;
  }

  char* rs(int r) const {
    return slab[r] + 2 * capacity;
  }

  char* ag(int r) const {
    return slab[r] + 3 * capacity;
  }

  uint32_t* epoch() const {
    return reinterpret_cast<uint32_t*>(slab[rank] + 4 * capacity);
  }

  uint32_t* ce_flag(int rank, int slot) const {
    return reinterpret_cast<uint32_t*>(slab[rank] + 4 * capacity + CE_FLAG_OFFSET +
                                       slot * SLOT_BYTES);
  }

  ~Handle() {
    cudaSetDevice(device);
    if (copy)
      cudaStreamSynchronize(copy);
    for (int k = 0; k < MAX_STEPS; ++k) {
      if (ready[k])
        cudaEventDestroy(ready[k]);
    }
    if (fork)
      cudaEventDestroy(fork);
    if (copy_done)
      cudaEventDestroy(copy_done);
    if (copy)
      cudaStreamDestroy(copy);
    if (pinned)
      cudaHostUnregister(mapping);
    if (mapping)
      munmap(mapping, flag_bytes);
    if (fd >= 0)
      close(fd);
  }
};

static void fork(Handle& h, cudaStream_t stream) {
  ck(cudaEventRecord(h.fork, stream));
  ck(cudaStreamWaitEvent(h.copy, h.fork));
}

static void join(Handle& h, cudaStream_t stream) {
  ck(cudaEventRecord(h.copy_done, h.copy));
  ck(cudaStreamWaitEvent(stream, h.copy_done));
}

static void write_flag(cudaStream_t stream, uint32_t* flag) {
  CUresult rc = cuStreamWriteValue32(reinterpret_cast<CUstream>(stream),
                                     reinterpret_cast<CUdeviceptr>(flag), 1, 0);
  if (rc != CUDA_SUCCESS)
    throw std::runtime_error("CE stream memory write failed: " + std::to_string(rc));
}

// TP4 COPY_ENGINE_BUTTERFLY. Split one piece into quarters A..D and follow R0.
//   peer           R2 (^2)       R1 (^1)       R1 (^1)       R2 (^2)
//   send / recv    CD / AB       B / A         A / B         AB / CD
//   result held    AB (2 ranks)  A (4 ranks)   AB (4 ranks)  ABCD (4 ranks)
// The first two receives contribute to sums. The last two fill missing ranges.
// Stage 1 writes the finished quarter to both user output and the IPC slot used
// by the next CE send. ready[slot] gates that piece while other pieces can overlap.
template <typename T>
static void butterfly(Handle& h, const T* input, T* output, size_t bytes, int pieces,
                      cudaStream_t stream) {
  int r = h.rank, a = r ^ 2, b = r ^ 1;
  ipc::ByteSpan payload{0, bytes};
  const char* in = reinterpret_cast<const char*>(input);
  char* out = reinterpret_cast<char*>(output);
  // Every peer finishes reading the previous gather before granting this
  // generation. Neither staging nor a queued user's output consumer is raced.
  begin_call<<<1, 32, 0, stream>>>(h.flags, h.epoch(), r);
  fork(h, stream);
  for (int stage = 0; stage < 4; ++stage)
    for (int p = 0; p < pieces; ++p) {
      int slot = stage * pieces + p, peer = (stage == 0 || stage == 3) ? a : b;
      ipc::ButterflyStep step(payload.split(p, pieces, 16), r, stage, 16);
      const auto send = step.send, recv = step.recv;
      if (stage > 0)
        ck(cudaStreamWaitEvent(h.copy, h.ready[(stage - 1) * pieces + p]));
      const char* source = stage == 0 ? in : stage == 1 ? h.acc() : h.out(r);
      char* remote = stage == 0 ? h.rs(peer) : stage == 1 ? h.ag(peer) : h.out(peer);
      ck(cudaMemcpyAsync(remote + send.offset, source + send.offset, send.bytes,
                         cudaMemcpyDeviceToDevice, h.copy));
      write_flag(h.copy, h.ce_flag(peer, slot));
      wait_clear<<<1, 1, 0, stream>>>(h.ce_flag(r, slot), h.flags);
      size_t off = recv.offset;
      const size_t packs = std::max<size_t>(1, recv.bytes / 16);
      const unsigned grid = static_cast<unsigned>(std::min<size_t>((packs + 255) / 256, 32));
      if (stage == 0)
        add_segments<T>
            <<<grid, 256, 0, stream>>>(h.acc() + off, in + off, h.rs(r) + off, recv.bytes, 1, 0);
      else if (stage == 1)
        reduce_to_output<T><<<grid, 256, 0, stream>>>(h.out(r) + off, out + off, h.acc() + off,
                                                      h.ag(r) + off, recv.bytes);
      ck(cudaEventRecord(h.ready[slot], stream));
      if (stage >= 2)
        copy_output<<<grid, 256, 0, stream>>>(out + off, h.out(r) + off, recv.bytes, 1, 0);
    }
  join(h, stream);
}

int64_t pipeline_workspace_size(int64_t max_numel) {
  pipeipc::require(max_numel > 0 && max_numel % 8 == 0, "invalid pipeline capacity");
  return 4 * max_numel * 2 + META_BYTES;
}

int64_t pipeline_flag_bytes(int64_t world) {
  pipeipc::require(world == 4, "pipeline supports TP4");
  return (world * pipeipc::RANK_SLOTS + 1) * pipeipc::SLOT_BYTES;
}

int64_t pipeline_init(tvm::ffi::Array<int64_t> ptrs, int64_t rank, int64_t max_numel,
                      tvm::ffi::String path) {
  using namespace pipeipc;
  require(ptrs.size() == 4, "pipeline supports TP4");
  require(rank >= 0 && rank < int64_t(ptrs.size()), "invalid rank");
  pipeline_workspace_size(max_numel);
  auto h = std::make_unique<Handle>();
  h->rank = rank;
  h->world = ptrs.size();
  h->capacity = max_numel * 2;
  ck(cudaGetDevice(&h->device));
  for (int r = 0; r < h->world; ++r) {
    require(ptrs[r] != 0, "null IPC slab");
    h->slab[r] = reinterpret_cast<char*>(ptrs[r]);
  }
  h->flag_bytes = pipeline_flag_bytes(h->world);
  h->fd = open(std::string(path).c_str(), O_RDWR | O_CLOEXEC | O_NOFOLLOW);
  require(h->fd >= 0, "cannot open process-shared flag file");
  struct stat st{};
  require(fstat(h->fd, &st) == 0 && st.st_uid == getuid() && S_ISREG(st.st_mode) &&
              size_t(st.st_size) == h->flag_bytes,
          "invalid process-shared flag file");
  void* mapping = mmap(nullptr, h->flag_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, h->fd, 0);
  require(mapping != MAP_FAILED, "mmap flags failed");
  h->mapping = static_cast<char*>(mapping);
  ck(cudaHostRegister(h->mapping, h->flag_bytes,
                      cudaHostRegisterMapped | cudaHostRegisterPortable));
  h->pinned = true;
  void* device_flags = nullptr;
  ck(cudaHostGetDevicePointer(&device_flags, h->mapping, 0));
  h->flags = {static_cast<char*>(device_flags), h->world};
  // CPU and GPU addresses are identical on the supported UVA Linux hosts.
  require(device_flags == h->mapping, "mapped flags require UVA-identical host/device pointers");
  ck(cudaMemset(h->slab[rank], 0, 4 * h->capacity + META_BYTES));
  ck(cudaStreamCreateWithFlags(&h->copy, cudaStreamNonBlocking));
  auto event = [](cudaEvent_t* e) { ck(cudaEventCreateWithFlags(e, cudaEventDisableTiming)); };
  event(&h->fork);
  event(&h->copy_done);
  for (int k = 0; k < MAX_STEPS; ++k) {
    event(&h->ready[k]);
  }
  return reinterpret_cast<int64_t>(h.release());
}

void pipeline_dispose(int64_t handle) {
  auto* h = reinterpret_cast<pipeipc::Handle*>(handle);
  ffi::CUDADeviceGuard guard(h->device);
  delete h;
}

void pipeline_all_reduce(int64_t handle, TensorView input, TensorView output, int64_t pieces) {
  using namespace pipeipc;
  auto& h = *reinterpret_cast<Handle*>(handle);
  ffi::CUDADeviceGuard guard(input.device().device_id);
  require(input.device().device_id == h.device && output.device().device_id == h.device,
          "pipeline tensor device mismatch");
  require(input.IsContiguous() && output.IsContiguous() && input.numel() == output.numel(),
          "pipeline requires equal contiguous input/output");
  require(encode_dlpack_dtype(input.dtype()) == encode_dlpack_dtype(output.dtype()),
          "pipeline dtype mismatch");
  require(pieces == 1 || pieces == 2, "pipeline supports one or two pieces");
  int64_t n = input.numel();
  require(n > 0 && size_t(n * 2) <= h.capacity && n % 8 == 0,
          "pipeline shape/capacity/alignment unsupported");
  require(input.data_ptr() != output.data_ptr(), "pipeline requires out-of-place output");
  auto stream = get_stream(input.device());
  switch (encode_dlpack_dtype(input.dtype())) {
    case bfloat16_code:
      butterfly(h, (const nv_bfloat16*)input.data_ptr(), (nv_bfloat16*)output.data_ptr(), n * 2,
                pieces, stream);
      break;
    case float16_code:
      butterfly(h, (const half*)input.data_ptr(), (half*)output.data_ptr(), n * 2, pieces, stream);
      break;
    default:
      throw std::invalid_argument("pipeline supports BF16/FP16 only");
  }
  ck(cudaPeekAtLastError());
}

tvm::ffi::Array<int64_t> pipeline_stats(int64_t handle) {
  return {0, 0, 0, 0};
}
}  // namespace pipeipc_ce
namespace pipeipc = ::pipeipc_ce;
TVM_FFI_DLL_EXPORT_TYPED_FUNC(pipeline_workspace_size, pipeipc::pipeline_workspace_size);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(pipeline_flag_bytes, pipeipc::pipeline_flag_bytes);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(pipeline_init, pipeipc::pipeline_init);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(pipeline_dispose, pipeipc::pipeline_dispose);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(pipeline_all_reduce, pipeipc::pipeline_all_reduce);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(pipeline_stats, pipeipc::pipeline_stats);
