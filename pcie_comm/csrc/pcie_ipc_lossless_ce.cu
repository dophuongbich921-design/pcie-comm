// Lossless TP2 exchange / TP4 butterfly using CUDA IPC and copy engines.
// The codec changes transported bytes, not the arithmetic precision.
#include "pcie_comm/comm/pcie_ipc_all_reduce.cuh"
#include "pcie_comm/comm/pcie_ipc_lossless_pooled.cuh"
#include "tvm_ffi_utils.h"
#include <tvm/ffi/container/array.h>
#include <tvm/ffi/string.h>
#include <cerrno>
#include <fcntl.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace pcie_comm_mean_pooled_ce {
namespace ipc = pcie_comm::comm::pcie_ipc;
constexpr int SLOT_BYTES = 128, RANK_SLOTS = 64, MAX_STEPS = 64, GRANT = 0;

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

__global__ void bump(uint32_t* epoch) {
  ++*epoch;
}

__global__ void publish(int32_t* flag, const uint32_t* epoch) {
  ipc::store_release_i32(flag, static_cast<int32_t>(*epoch));
}

__device__ void fatal_if(Flags f) {
  if (ipc::load_acquire_i32(f.error()))
    asm volatile("trap;");
}

__global__ void wait(int32_t* flag, const uint32_t* epoch, Flags f) {
  int32_t target = static_cast<int32_t>(*epoch);
  while (!ipc::generation_reached(ipc::load_acquire_i32(flag), target)) {
    fatal_if(f);
    __nanosleep(200);
  }
}

__global__ void grant_wait(Flags f, const uint32_t* epoch, int rank) {
  for (int r = 0; r < f.world; ++r)
    if (r != rank) {
      int32_t target = static_cast<int32_t>(*epoch);
      while (!ipc::generation_reached(ipc::load_acquire_i32(f.at(r, GRANT)), target)) {
        fatal_if(f);
        __nanosleep(200);
      }
    }
}

__global__ void wait_payload(uint32_t* flag, const uint32_t* epoch, Flags f) {
  // An ordered CE copy publishes the epoch after the payload and mode.
  while (!ipc::generation_reached(ipc::load_acquire_i32(reinterpret_cast<int32_t*>(flag)),
                                  static_cast<int32_t>(*epoch))) {
    fatal_if(f);
    __nanosleep(200);
  }
}

struct CodecMeta {
  uint32_t mode, epoch;
};

struct Handle {
  int rank = 0, world = 0, device = 0, fd = -1;
  size_t capacity = 0, flag_bytes = 0;
  char* slab[4]{};
  char* mapping = nullptr;
  bool pinned = false;
  Flags flags{};
  cudaStream_t copy{}, notify{};
  cudaEvent_t fork{}, copy_done{}, notify_done{}, copied[MAX_STEPS]{}, ready[MAX_STEPS]{};

  size_t metadata_offset() const {
    return (world == 2 ? 4 : 6) * capacity;
  }

  char* acc() const {
    return slab[rank];
  }

  char* rs(int peer) const {
    return slab[peer] + 2 * capacity;
  }

  CodecMeta* incoming(int peer, int piece) const {
    return reinterpret_cast<CodecMeta*>(slab[peer] + metadata_offset() + piece * 128);
  }

  CodecMeta* outgoing(int piece) const {
    return reinterpret_cast<CodecMeta*>(slab[rank] + metadata_offset() + 16384 + piece * 128);
  }

  int32_t* validity() const {
    return reinterpret_cast<int32_t*>(slab[rank] + metadata_offset() + 12288);
  }

  uint32_t* epoch() const {
    return reinterpret_cast<uint32_t*>(slab[rank] + metadata_offset() + 8192);
  }

  ~Handle() {
    cudaSetDevice(device);
    if (copy)
      cudaStreamSynchronize(copy);
    if (notify)
      cudaStreamSynchronize(notify);
    for (int index = 0; index < MAX_STEPS; ++index) {
      if (copied[index])
        cudaEventDestroy(copied[index]);
      if (ready[index])
        cudaEventDestroy(ready[index]);
    }
    if (fork)
      cudaEventDestroy(fork);
    if (copy_done)
      cudaEventDestroy(copy_done);
    if (notify_done)
      cudaEventDestroy(notify_done);
    if (copy)
      cudaStreamDestroy(copy);
    if (notify)
      cudaStreamDestroy(notify);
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
  ck(cudaStreamWaitEvent(h.notify, h.fork));
}

static void join(Handle& h, cudaStream_t stream) {
  ck(cudaEventRecord(h.copy_done, h.copy));
  ck(cudaEventRecord(h.notify_done, h.notify));
  ck(cudaStreamWaitEvent(stream, h.copy_done));
  ck(cudaStreamWaitEvent(stream, h.notify_done));
}

__device__ uint32_t load_word(const char* p, size_t i) {
  if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0)
    return reinterpret_cast<const uint32_t*>(p)[i];
  const uint16_t* words = reinterpret_cast<const uint16_t*>(p);
  return uint32_t(words[2 * i]) | (uint32_t(words[2 * i + 1]) << 16);
}

// Stage the raw prefix and fallback tail together before signaling readiness.
// Their destinations are disjoint; the copy stream publishes mode then epoch
// only after this kernel and the fixed-size prefix copy have completed.
__global__ void stage_payload(const int32_t* valid, const char* raw, char* packed, char* remote,
                              size_t bytes, size_t prefix_bytes, CodecMeta* metadata) {
  int mode = *valid;
  if (blockIdx.x == 0 && threadIdx.x == 0)
    metadata->mode = mode;
  if (mode == 1)
    return;
  if (mode == 0) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < prefix_bytes / 4;
         i += gridDim.x * (size_t)blockDim.x)
      reinterpret_cast<uint32_t*>(packed)[i] = load_word(raw, i);
  }
  size_t prefix = bytes / 512 * pcie_comm_lossless_mean_codec::kBytes;
  size_t tail = mode == 2 ? bytes / 512 * 8 : bytes - prefix;
  const char* source = (mode == 2 ? packed : raw) + prefix;
  remote += prefix;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < tail / 4;
       i += gridDim.x * (size_t)blockDim.x)
    reinterpret_cast<uint32_t*>(remote)[i] = load_word(source, i);
  __threadfence_system();
}

template <typename T>
__device__ uint32_t sum_two(uint32_t a, uint32_t b);

template <>
__device__ uint32_t sum_two<__nv_bfloat16>(uint32_t a, uint32_t b) {
  union Value {
    uint32_t word;
    __nv_bfloat162 pair;
  };

  Value x, y, z;
  x.word = a;
  y.word = b;
  z.pair = __hadd2(x.pair, y.pair);
  return z.word;
}

template <>
__device__ uint32_t sum_two<half>(uint32_t a, uint32_t b) {
  union Value {
    uint32_t word;
    __half2 pair;
  };

  Value x, y, z;
  x.word = a;
  y.word = b;
  z.pair = __hadd2(x.pair, y.pair);
  return z.word;
}

template <typename T, bool Add = true>
__global__ void decode_reduce(char* output, const char* input, const uint8_t* received,
                              size_t bytes, const CodecMeta* metadata) {
  bool compressed = metadata->mode != 0;
  const uint16_t* src = reinterpret_cast<const uint16_t*>(input);
  uint16_t* dst = reinterpret_cast<uint16_t*>(output);
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < bytes / 4;
       i += gridDim.x * (size_t)blockDim.x) {
    uint32_t local = 0;
    if constexpr (Add) {
      if ((reinterpret_cast<uintptr_t>(input) & 3u) == 0)
        local = reinterpret_cast<const uint32_t*>(input)[i];
      else
        local = uint32_t(src[2 * i]) | (uint32_t(src[2 * i + 1]) << 16);
    }
    uint32_t remote;
    if (!compressed)
      remote = reinterpret_cast<const uint32_t*>(received)[i];
    else {
      unsigned lane = (i % 128) * 2;
      remote = uint32_t(pcie_comm_mean_pooled::decode(received, i / 128, lane, bytes / 512,
                                                      metadata->mode)) |
               (uint32_t(pcie_comm_mean_pooled::decode(received, i / 128, lane + 1, bytes / 512,
                                                       metadata->mode))
                << 16);
    }
    uint32_t result = remote;
    if constexpr (Add)
      result = sum_two<T>(local, remote);
    if ((reinterpret_cast<uintptr_t>(output) & 3u) == 0)
      reinterpret_cast<uint32_t*>(output)[i] = result;
    else {
      dst[2 * i] = uint16_t(result);
      dst[2 * i + 1] = uint16_t(result >> 16);
    }
  }
}

template <typename T>
static void exchange(Handle& h, const T* input, T* output, size_t bytes, int pieces,
                     cudaStream_t stream, int grid) {
  int r = h.rank, peer = 1 - r;
  size_t PB = bytes / pieces, blocks = PB / 512,
         CB = blocks * pcie_comm_lossless_mean_codec::kBytes;
  const char* in = reinterpret_cast<const char*>(input);
  char* out = reinterpret_cast<char*>(output);
  require(PB % 512 == 0, "codec piece must contain whole 256-element blocks");
  ck(cudaMemsetAsync(h.validity(), 1, pieces * sizeof(int32_t), stream));
  bump<<<1, 1, 0, stream>>>(h.epoch());
  publish<<<1, 1, 0, stream>>>(h.flags.at(r, GRANT), h.epoch());
  grant_wait<<<1, 1, 0, stream>>>(h.flags, h.epoch(), r);
  fork(h, stream);
  // Fixed-size compressed prefix goes through CE even when the input is raw.
  // Raw pieces overwrite this prefix with raw bytes and append the missing tail
  // with an SM kernel; every decision is made from the current input on the GPU.
  for (int p = 0; p < pieces; ++p) {
    pcie_comm_mean_pooled::encode(reinterpret_cast<const uint16_t*>(in + p * PB),
                                  reinterpret_cast<uint8_t*>(h.acc() + p * PB), h.validity() + p,
                                  h.validity() + 64 + p, blocks, h.notify);
    stage_payload<<<128, 256, 0, h.notify>>>(h.validity() + p, in + p * PB, h.acc() + p * PB,
                                             h.rs(peer) + p * PB, PB, CB, h.outgoing(p));
    ck(cudaEventRecord(h.ready[p], h.notify));
    ck(cudaStreamWaitEvent(h.copy, h.ready[p]));
    ck(cudaMemcpyAsync(h.rs(peer) + p * PB, h.acc() + p * PB, CB, cudaMemcpyDeviceToDevice,
                       h.copy));
    // Separate ordered copies make mode visibility precede the generation flag.
    ck(cudaMemcpyAsync(&h.incoming(peer, p)->mode, &h.outgoing(p)->mode, 4,
                       cudaMemcpyDeviceToDevice, h.copy));
    ck(cudaMemcpyAsync(&h.incoming(peer, p)->epoch, h.epoch(), 4, cudaMemcpyDeviceToDevice,
                       h.copy));
    wait_payload<<<1, 1, 0, stream>>>(&h.incoming(r, p)->epoch, h.epoch(), h.flags);
    decode_reduce<T><<<grid, 256, 0, stream>>>(out + p * PB, in + p * PB,
                                               reinterpret_cast<const uint8_t*>(h.rs(r) + p * PB),
                                               PB, h.incoming(r, p));
  }
  join(h, stream);
  ck(cudaGetLastError());
}

template <typename T>
static void butterfly_four(Handle& h, const T* input, T* output, size_t bytes, int pieces,
                           cudaStream_t stream, int grid) {
  int r = h.rank, a = r ^ 2, b = r ^ 1;
  size_t B = bytes / pieces, H = B / 2, S = B / 4, ownHalf = (r >> 1) * H, ownQ = r * S,
         otherQ = ownHalf + (1 - (r & 1)) * S;
  require(S % 512 == 0, "codec quarter must contain whole 256-element blocks");
  const char* in = reinterpret_cast<const char*>(input);
  char* out = reinterpret_cast<char*>(output);
  ck(cudaMemsetAsync(h.validity(), 1, 4 * pieces * sizeof(int32_t), stream));
  bump<<<1, 1, 0, stream>>>(h.epoch());
  publish<<<1, 1, 0, stream>>>(h.flags.at(r, GRANT), h.epoch());
  grant_wait<<<1, 1, 0, stream>>>(h.flags, h.epoch(), r);
  fork(h, stream);
  for (int stage = 0; stage < 4; ++stage)
    for (int p = 0; p < pieces; ++p) {
      int slot = stage * pieces + p, peer = (stage == 0 || stage == 3) ? a : b;
      size_t off = p * B, PB = (stage == 0 || stage == 3) ? H : S;
      size_t stage_off = stage == 0   ? 0
                         : stage == 1 ? bytes / 2
                         : stage == 2 ? 3 * bytes / 4
                                      : bytes;
      size_t transport_off = stage_off + p * PB, blocks = PB / 512,
             CB = blocks * pcie_comm_lossless_mean_codec::kBytes;
      const char* source = stage == 0   ? in + off + H - ownHalf
                           : stage == 1 ? h.acc() + off + otherQ
                           : stage == 2 ? out + off + ownQ
                                        : out + off + ownHalf;
      char* packed = h.slab[r] + h.capacity + transport_off;
      char* remote = h.slab[peer] + 3 * h.capacity + transport_off;
      char* received = h.slab[r] + 3 * h.capacity + transport_off;
      if (stage > 0)
        ck(cudaStreamWaitEvent(h.notify, h.copied[(stage - 1) * pieces + p]));
      pcie_comm_mean_pooled::encode(reinterpret_cast<const uint16_t*>(source),
                                    reinterpret_cast<uint8_t*>(packed), h.validity() + slot,
                                    h.validity() + 64 + slot, blocks, h.notify);
      stage_payload<<<128, 256, 0, h.notify>>>(h.validity() + slot, source, packed, remote, PB,
                                               CB, h.outgoing(slot));
      ck(cudaEventRecord(h.ready[slot], h.notify));
      ck(cudaStreamWaitEvent(h.copy, h.ready[slot]));
      ck(cudaMemcpyAsync(remote, packed, CB, cudaMemcpyDeviceToDevice, h.copy));
      ck(cudaMemcpyAsync(&h.incoming(peer, slot)->mode, &h.outgoing(slot)->mode, 4,
                         cudaMemcpyDeviceToDevice, h.copy));
      ck(cudaMemcpyAsync(&h.incoming(peer, slot)->epoch, h.epoch(), 4, cudaMemcpyDeviceToDevice,
                         h.copy));
      wait_payload<<<1, 1, 0, stream>>>(&h.incoming(r, slot)->epoch, h.epoch(), h.flags);
      const auto* payload = reinterpret_cast<const uint8_t*>(received);
      if (stage == 0)
        decode_reduce<T><<<grid, 256, 0, stream>>>(h.acc() + off + ownHalf, in + off + ownHalf,
                                                   payload, PB, h.incoming(r, slot));
      else if (stage == 1)
        decode_reduce<T><<<grid, 256, 0, stream>>>(out + off + ownQ, h.acc() + off + ownQ, payload,
                                                   PB, h.incoming(r, slot));
      else if (stage == 2)
        decode_reduce<T, false><<<grid, 256, 0, stream>>>(out + off + otherQ, nullptr, payload, PB,
                                                          h.incoming(r, slot));
      else
        decode_reduce<T, false><<<grid, 256, 0, stream>>>(out + off + H - ownHalf, nullptr, payload,
                                                          PB, h.incoming(r, slot));
      ck(cudaEventRecord(h.copied[slot], stream));
    }
  join(h, stream);
  ck(cudaGetLastError());
}

int64_t pipeline_workspace_size(int64_t max_numel, int64_t world) {
  require((world == 2 || world == 4) && max_numel > 0 && max_numel % 8 == 0,
          "invalid lossless capacity/world");
  return (world == 2 ? 4 : 6) * max_numel * 2 + 32768;
}

int64_t pipeline_flag_bytes(int64_t world) {
  require(world == 2 || world == 4, "invalid lossless CE world");
  return (world * RANK_SLOTS + 1) * SLOT_BYTES;
}

int64_t pipeline_init(tvm::ffi::Array<int64_t> ptrs, int64_t rank, int64_t max_numel,
                      tvm::ffi::String path, bool rdma, tvm::ffi::String nic, int64_t port,
                      int64_t cpu) {
  require(ptrs.size() == 2 || ptrs.size() == 4, "lossless CE requires TP2 or TP4");
  require(rank >= 0 && rank < int64_t(ptrs.size()), "invalid rank");
  require(!rdma, "module was built without RDMA");
  pipeline_workspace_size(max_numel, ptrs.size());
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

  struct stat st {};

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
  ck(cudaMemset(h->slab[rank], 0, h->metadata_offset() + 32768));
  ck(cudaStreamCreateWithFlags(&h->copy, cudaStreamNonBlocking));
  ck(cudaStreamCreateWithFlags(&h->notify, cudaStreamNonBlocking));
  auto event = [](cudaEvent_t* e) { ck(cudaEventCreateWithFlags(e, cudaEventDisableTiming)); };
  event(&h->fork);
  event(&h->copy_done);
  event(&h->notify_done);
  for (int k = 0; k < MAX_STEPS; ++k) {
    event(&h->copied[k]);
    event(&h->ready[k]);
  }
  return reinterpret_cast<int64_t>(h.release());
}

tvm::ffi::Array<int64_t> pipeline_metadata(int64_t handle) {
  (void)handle;
  return {0, 0, 0, 0, 0, 0};
}

void pipeline_connect(int64_t handle, tvm::ffi::Array<int64_t> remote) {
  (void)handle;
  (void)remote;
}

void pipeline_dispose(int64_t handle) {
  auto* h = reinterpret_cast<Handle*>(handle);
  ffi::CUDADeviceGuard guard(h->device);
  delete h;
}

void pipeline_all_reduce(int64_t handle, TensorView input, TensorView output, int64_t config) {
  auto& h = *reinterpret_cast<Handle*>(handle);
  ffi::CUDADeviceGuard guard(input.device().device_id);
  require(input.device().device_id == h.device && output.device().device_id == h.device,
          "lossless device mismatch");
  require(input.IsContiguous() && output.IsContiguous() && input.numel() == output.numel(),
          "lossless requires equal contiguous input/output");
  auto type = encode_dlpack_dtype(input.dtype());
  require(type == encode_dlpack_dtype(output.dtype()) &&
              (type == bfloat16_code || type == float16_code),
          "lossless supports BF16/FP16 only");
  int pieces = int(config % 128), grid = int(config / 128);
  require(pieces > 0 && (pieces & (pieces - 1)) == 0 && pieces <= (h.world == 2 ? 64 : 16),
          "invalid lossless piece count");
  require(grid >= 4 && grid <= 2048, "invalid lossless reduction grid");
  size_t count = input.numel(), bytes = count * 2;
  require(count > 0 && bytes <= h.capacity && count % ((h.world == 2 ? 1 : 4) * pieces * 256) == 0,
          "unsupported lossless shape/capacity");
  uintptr_t x = reinterpret_cast<uintptr_t>(input.data_ptr()),
            y = reinterpret_cast<uintptr_t>(output.data_ptr());
  require(x + bytes <= y || y + bytes <= x, "lossless input/output must not overlap");
  auto stream = get_stream(input.device());
  if (type == bfloat16_code) {
    if (h.world == 2)
      exchange(h, (const nv_bfloat16*)input.data_ptr(), (nv_bfloat16*)output.data_ptr(), bytes,
               pieces, stream, grid);
    else
      butterfly_four(h, (const nv_bfloat16*)input.data_ptr(), (nv_bfloat16*)output.data_ptr(),
                     bytes, pieces, stream, grid);
  } else {
    if (h.world == 2)
      exchange(h, (const half*)input.data_ptr(), (half*)output.data_ptr(), bytes, pieces, stream,
               grid);
    else
      butterfly_four(h, (const half*)input.data_ptr(), (half*)output.data_ptr(), bytes, pieces,
                     stream, grid);
  }
  ck(cudaPeekAtLastError());
}

tvm::ffi::Array<int64_t> pipeline_stats(int64_t handle) {
  (void)handle;
  return {0, 0, 0, 0};
}

tvm::ffi::Array<int64_t> pipeline_codec_modes(int64_t handle, int64_t pieces) {
  auto& h = *reinterpret_cast<Handle*>(handle);
  int slots = (h.world == 2 ? 1 : 4) * pieces;
  require(slots > 0 && slots <= 64, "invalid stats piece count");
  std::vector<int32_t> values(slots);
  ck(cudaMemcpy(values.data(), h.validity(), slots * 4, cudaMemcpyDeviceToHost));
  int64_t counts[3] = {0, 0, 0};
  for (auto value : values) {
    require(value >= 0 && value <= 2, "invalid codec mode");
    ++counts[value];
  }
  return {counts[0], counts[1], counts[2]};
}

tvm::ffi::Array<int64_t> pipeline_codec_stats(int64_t handle, int64_t pieces) {
  auto& h = *reinterpret_cast<Handle*>(handle);
  int slots = (h.world == 2 ? 1 : 4) * pieces;
  require(slots > 0 && slots <= 64, "invalid stats piece count");
  std::vector<int32_t> values(slots);
  ck(cudaMemcpy(values.data(), h.validity(), slots * 4, cudaMemcpyDeviceToHost));
  int compressed = 0;
  for (auto value : values)
    compressed += value != 0;
  return {compressed, slots};
}
}  // namespace pcie_comm_mean_pooled_ce

TVM_FFI_DLL_EXPORT_TYPED_FUNC(pipeline_workspace_size,
                              pcie_comm_mean_pooled_ce::pipeline_workspace_size);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(pipeline_flag_bytes, pcie_comm_mean_pooled_ce::pipeline_flag_bytes);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(pipeline_init, pcie_comm_mean_pooled_ce::pipeline_init);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(pipeline_metadata, pcie_comm_mean_pooled_ce::pipeline_metadata);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(pipeline_connect, pcie_comm_mean_pooled_ce::pipeline_connect);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(pipeline_dispose, pcie_comm_mean_pooled_ce::pipeline_dispose);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(pipeline_all_reduce, pcie_comm_mean_pooled_ce::pipeline_all_reduce);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(pipeline_stats, pcie_comm_mean_pooled_ce::pipeline_stats);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(pipeline_codec_stats, pcie_comm_mean_pooled_ce::pipeline_codec_stats);

TVM_FFI_DLL_EXPORT_TYPED_FUNC(pipeline_codec_modes, pcie_comm_mean_pooled_ce::pipeline_codec_modes);
