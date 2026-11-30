// Lossless BF16 collectives using CUDA IPC and copy engines.
// The codec changes transported bytes, not the arithmetic precision.
#include "pcie_comm/comm/pcie_ipc_grant.cuh"
#include "pcie_comm/comm/pcie_ipc_lossless_pooled.cuh"
#include "pcie_comm/comm/pcie_ipc_partition.cuh"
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
namespace codec = pcie_comm_mean_pooled;
namespace ipc = pcie_comm::comm::pcie_ipc;
constexpr int SLOT_BYTES = 128, RANK_SLOTS = 64, MAX_STEPS = 64;

// TP4 needs three encoding slots and two final incoming quarter slots per piece.
constexpr int MAX_INCOMING = 5 * 16;
static_assert(MAX_INCOMING * codec::kMetaStride + 2 * sizeof(uint32_t) <= 12288);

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

using codec::CodecMeta;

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

__global__ void begin_call(Flags flags, uint32_t* epoch, int rank, CodecMeta* inbox,
                           codec::RetryState* retry, int32_t* validity) {
  const unsigned slot = threadIdx.x;
  for (unsigned i = slot; i < MAX_INCOMING; i += blockDim.x)
    reinterpret_cast<CodecMeta*>(reinterpret_cast<char*>(inbox) + i * codec::kMetaStride)->mode = 3;
  retry[slot] = {1, 1, 0};
  validity[slot] = -1;
  ipc::grant_peers(flags, epoch, rank);
}

template <bool Fused = false>
__device__ unsigned await_mode(CodecMeta* meta, const uint32_t* epoch, Flags flags) {
  const auto target = *epoch;
  unsigned spins = 0;
  for (;;) {
    if (static_cast<uint32_t>(ipc::load_acquire_i32(reinterpret_cast<int32_t*>(&meta->epoch))) ==
        target) {
      unsigned mode = ipc::load_acquire_i32(reinterpret_cast<int32_t*>(&meta->mode));
      if (mode <= 2 || mode == codec::narrow::kMode) {
        asm volatile("" ::: "memory");
        return mode;
      }
    }
    // The inbox is local GPU memory. Sample the mapped host error word less
    // often so a fused decoder's waiting CTAs do not flood PCIe with reads.
    if constexpr (Fused) {
      if ((++spins & 255u) == 0)
        fatal_if(flags);
    } else {
      fatal_if(flags);
    }
    __nanosleep(200);
  }
}

__global__ void wait_payload(CodecMeta* meta, const uint32_t* epoch, Flags flags) {
  await_mode(meta, epoch, flags);
}

enum class Operation {
  Reduce,
  GatherDoubling,
  GatherRing,
  IslandReduce,
  IslandReduceStaggered,
  GatherRelayOne,
  GatherRelayTwo,
  GatherRotatingRing,
  IslandReduceNarrow,
  GatherRotatingRingNarrow
};

static int payload_banks(int world, Operation op) {
  if (op == Operation::GatherRing)
    return world;
  // The last doubling stage reuses receive banks while retaining images for forwarding.
  if (op == Operation::GatherDoubling)
    return world / 2 + (world == 8 ? 2 : 1);
  return world == 2 ? 2 : world == 4 ? 5 : 4;
}

struct Handle {
  int rank = 0, world = 0, device = 0, fd = -1;
  int encoder_limit = 1, narrow_encoder_limit = 1, wait_grid_limit = 1;
  size_t capacity = 0, flag_bytes = 0;
  char* slab[8]{};
  char* mapping = nullptr;
  bool pinned = false, fuse_wait = false, narrow = false;
  Operation layout = Operation::Reduce;
  Flags flags{};
  cudaStream_t copy{}, notify{}, decode{}, finish{};
  cudaEvent_t prefix_done{}, finish_done{};
  cudaEvent_t fork{}, copy_done{}, notify_done{}, decode_done{}, copied[MAX_STEPS]{},
      ready[MAX_STEPS]{};

  size_t metadata_offset() const {
    return payload_banks(world, layout) * capacity;
  }

  char* acc() const {
    return slab[rank];
  }

  CodecMeta* incoming(int peer, int piece) const {
    return reinterpret_cast<CodecMeta*>(slab[peer] + metadata_offset() +
                                        piece * codec::kMetaStride);
  }

  CodecMeta* outgoing(int piece) const {
    return reinterpret_cast<CodecMeta*>(slab[rank] + metadata_offset() + 16384 +
                                        piece * codec::kMetaStride);
  }

  int32_t* validity() const {
    return reinterpret_cast<int32_t*>(slab[rank] + metadata_offset() + 12288);
  }

  codec::RetryState* retry() const {
    return reinterpret_cast<codec::RetryState*>(validity() + MAX_STEPS);
  }

  uint32_t* epoch() const {
    return reinterpret_cast<uint32_t*>(slab[rank] + metadata_offset() +
                                       MAX_INCOMING * codec::kMetaStride);
  }

  unsigned* suffix_arrivals() const {
    return epoch() + 1;
  }

  ~Handle() {
    cudaSetDevice(device);
    if (finish)
      cudaStreamSynchronize(finish);
    if (copy)
      cudaStreamSynchronize(copy);
    if (notify)
      cudaStreamSynchronize(notify);
    if (decode)
      cudaStreamSynchronize(decode);
    for (int index = 0; index < MAX_STEPS; ++index) {
      if (copied[index])
        cudaEventDestroy(copied[index]);
      if (ready[index])
        cudaEventDestroy(ready[index]);
    }
    if (prefix_done)
      cudaEventDestroy(prefix_done);
    if (finish_done)
      cudaEventDestroy(finish_done);
    if (finish)
      cudaStreamDestroy(finish);
    if (fork)
      cudaEventDestroy(fork);
    if (decode_done)
      cudaEventDestroy(decode_done);
    if (decode)
      cudaStreamDestroy(decode);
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
  ck(cudaStreamWaitEvent(h.decode, h.fork));
}

static void join(Handle& h, cudaStream_t stream) {
  ck(cudaEventRecord(h.copy_done, h.copy));
  ck(cudaEventRecord(h.notify_done, h.notify));
  ck(cudaStreamWaitEvent(stream, h.copy_done));
  ck(cudaStreamWaitEvent(stream, h.notify_done));
  ck(cudaEventRecord(h.finish_done, h.finish));
  ck(cudaStreamWaitEvent(stream, h.finish_done));
  ck(cudaEventRecord(h.decode_done, h.decode));
  ck(cudaStreamWaitEvent(stream, h.decode_done));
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

template <typename T, bool Add, bool Wait>
__global__ void decode_reduce(char* output, const char* input, const uint8_t* received,
                              size_t bytes, CodecMeta* metadata, const uint32_t* epoch,
                              Flags flags) {
  unsigned wire_mode;
  if constexpr (Wait) {
    __shared__ unsigned ready_mode;
    if (!threadIdx.x)
      ready_mode = await_mode<true>(metadata, epoch, flags);
    __syncthreads();
    wire_mode = ready_mode;
  } else {
    wire_mode = metadata->mode;
  }
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < bytes / 16;
       i += size_t(gridDim.x) * blockDim.x) {
    uint4 v = codec::decode16(received, i, bytes, wire_mode);
    if constexpr (Add) {
      uint4 local = codec::load16(input + 16 * i);
      v = make_uint4(sum_two<T>(local.x, v.x), sum_two<T>(local.y, v.y), sum_two<T>(local.z, v.z),
                     sum_two<T>(local.w, v.w));
    }
    codec::store16(output + 16 * i, v);
  }
}

// Large grids wait with one CTA so peer-dependent consumers cannot occupy
// all SMs while our cooperative encoder or a sender's suffix is outstanding.
template <typename T, bool Add = true>
static void receive(Handle& h, char* output, const char* input, const char* wire, size_t bytes,
                    CodecMeta* meta, int grid) {
  const int blocks = std::max<size_t>(1, std::min<size_t>(grid, (bytes + 4095) / 4096));
  const auto* src = reinterpret_cast<const uint8_t*>(wire);
  if (h.fuse_wait && blocks <= h.wait_grid_limit) {
    decode_reduce<T, Add, true>
        <<<blocks, 256, 0, h.decode>>>(output, input, src, bytes, meta, h.epoch(), h.flags);
  } else {
    wait_payload<<<1, 1, 0, h.decode>>>(meta, h.epoch(), h.flags);
    decode_reduce<T, Add, false>
        <<<blocks, 256, 0, h.decode>>>(output, input, src, bytes, meta, h.epoch(), h.flags);
  }
}

// The GPU advances the epoch on each call, including graph replay. Each rank
// clears its inbox before granting peers permission to write.
// The caller joins encoding, CE, suffix publication and decoding before the next call can reuse their
// slots, including when switching between ring and doubling.
static void begin(Handle& h, cudaStream_t stream) {
  begin_call<<<1, MAX_STEPS, 0, stream>>>(h.flags, h.epoch(), h.rank, h.incoming(h.rank, 0),
                                          h.retry(), h.validity());
  fork(h, stream);
}

static void encode(Handle& h, int slot, const char* source, char* packed, size_t bytes) {
  if (h.narrow) {
    ck(codec::encode<true>(source, packed, bytes, h.validity() + slot, h.retry() + slot,
                           h.outgoing(slot), h.epoch(), h.narrow_encoder_limit, h.notify));
  } else {
    ck(codec::encode<false>(source, packed, bytes, h.validity() + slot, h.retry() + slot,
                            h.outgoing(slot), h.epoch(), h.encoder_limit, h.notify));
  }
}

// A short piece uses a pooled-size prefix to avoid an SM suffix for either
// compressed format. On long pieces use the compact prefix to save PCIe bytes.
// The decoder always uses the original format's tail offset.
constexpr size_t kPooledPrefixLimit = 512 * 1024;

__global__ void finish_push(const CodecMeta* meta, const char* src, char* dst, size_t bytes,
                            size_t prefix, unsigned* completed, CodecMeta* incoming) {
  const auto format = *meta;
  const size_t end = codec::wire_bytes(bytes, format.mode);
  if (prefix < end) {
    codec::copy_wire(dst + prefix, src + prefix, end - prefix);
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x || atomicInc(completed, gridDim.x - 1) != gridDim.x - 1)
      return;
  } else if (blockIdx.x || threadIdx.x) {
    return;
  }
  // Publish the dynamic format first, then commit the epoch. The inbox mode
  // was invalidated before GRANT, including when the 32-bit epoch wraps.
  ipc::store_release_i32(reinterpret_cast<int32_t*>(&incoming->mode), format.mode);
  ipc::store_release_i32(reinterpret_cast<int32_t*>(&incoming->epoch), format.epoch);
}

static void push(Handle& h, int peer, int slot, const char* packed, char* remote, size_t bytes,
                 const CodecMeta* meta) {
  const unsigned prefix_mode = bytes <= kPooledPrefixLimit ? 2 : (h.narrow ? codec::narrow::kMode : 1);
  const size_t prefix = codec::wire_bytes(bytes, prefix_mode);
  ck(cudaMemcpyAsync(remote, packed, prefix, cudaMemcpyDeviceToDevice, h.copy));
  ck(cudaEventRecord(h.prefix_done, h.copy));
  ck(cudaStreamWaitEvent(h.finish, h.prefix_done));
  const unsigned blocks = std::clamp<size_t>((bytes - prefix + 4095) / 4096, 1, 64);
  // All finish kernels share one ordered stream; atomicInc wraps on the last CTA.
  finish_push<<<blocks, 256, 0, h.finish>>>(meta, packed, remote, bytes, prefix,
                                            h.suffix_arrivals(), h.incoming(peer, slot));
}

static void transfer(Handle& h, int peer, int slot, const char* packed, char* remote, size_t bytes,
                     const CodecMeta* meta) {
  ck(cudaEventRecord(h.ready[slot], h.notify));
  ck(cudaStreamWaitEvent(h.copy, h.ready[slot]));
  push(h, peer, slot, packed, remote, bytes, meta);
}

// LOSSLESS_CODEC AllReduce at TP2/TP8. Follow one element on R0. Digits denote source ranks.
//   TP2   0 --exchange with R1 and add--> (0+1)
//   TP8   0 --^4--> (0+4) --^2--> ((0+4)+(2+6)) --^1--> add R1's four-rank sum
// Each stage encodes its new BF16 partial sum. Before encoding again, wait for
// the piece's add and for CE to finish reading the shared packed bank.
// Transport preserves every bit. Each addition rounds at its place in the tree.
template <typename T>
static void exchange(Handle& h, const T* input, T* output, size_t bytes, int pieces,
                     cudaStream_t stream, int grid) {
  const int r = h.rank;
  const char* in = reinterpret_cast<const char*>(input);
  char* out = reinterpret_cast<char*>(output);
  begin(h, stream);
  // TP2 uses one exchange; TP8 sums pairs in XOR 4, 2, 1 order.
  for (int mask = h.world / 2, stage = 0; mask; mask >>= 1, ++stage) {
    if (stage)
      ck(cudaStreamWaitEvent(h.notify, h.copy_done));  // packed bank is free
    for (int p = 0; p < pieces; ++p) {
      const int slot = stage * pieces + p, peer = r ^ mask;
      auto span = ipc::ByteSpan{0, bytes}.split(p, pieces, 512);
      char* packed = h.acc() + span.offset;
      size_t offset = (stage + 1) * h.capacity + span.offset;
      const char* source = (stage ? out : in) + span.offset;
      if (stage)
        ck(cudaStreamWaitEvent(h.notify, h.copied[slot - pieces]));
      encode(h, slot, source, packed, span.bytes);
      transfer(h, peer, slot, packed, h.slab[peer] + offset, span.bytes, h.outgoing(slot));
      // Encoding and the in-place sum both access the local partial result.
      ck(cudaStreamWaitEvent(h.decode, h.ready[slot]));
      receive<T>(h, out + span.offset, source, h.slab[r] + offset, span.bytes, h.incoming(r, slot),
                 grid);
      ck(cudaEventRecord(h.copied[slot], h.decode));
    }
    if (mask > 1)
      ck(cudaEventRecord(h.copy_done, h.finish));  // prefix and raw suffix consumed
  }
  join(h, stream);
}

// Finish the second island-local AllGather hop without decoding and re-encoding.
static void forward_quarters(Handle& h, char* out, size_t bytes, int pieces, int grid, int stage,
                             size_t received_bank, size_t far_bank) {
  const int r = h.rank, far_peer = r ^ 2;
  for (int p = 0; p < pieces; ++p) {
    const auto span = ipc::ByteSpan{0, bytes}.split(p, pieces, 512);
    const ipc::ButterflyStep local(span, r & 3, 2, 512), far(span, far_peer & 3, 2, 512);
    const int src_slot = stage * pieces + p;
    // The neighbor's original wire image stays live through join + the next
    // grant. Forwarding and the local stage-2 decode may read it independently.
    auto* meta = h.incoming(r, src_slot);
    wait_payload<<<1, 1, 0, h.copy>>>(meta, h.epoch(), h.flags);
    const auto tx = local.recv;
    push(h, far_peer, (stage + 2) * pieces + p, h.slab[r] + received_bank * h.capacity + tx.offset,
         h.slab[far_peer] + far_bank * h.capacity + tx.offset, tx.bytes, meta);
    for (int relay = 0; relay < 2; ++relay) {
      const auto rx = relay ? far.recv : far.send;
      receive<__nv_bfloat16, false>(h, out + rx.offset, nullptr,
                                    h.slab[r] + far_bank * h.capacity + rx.offset, rx.bytes,
                                    h.incoming(r, (stage + 1 + relay) * pieces + p), grid);
    }
  }
}

// LOSSLESS_CODEC AllReduce at TP4. Follow R0 for one piece split into quarters A..D.
//   peer           R2                 R1                 R1           R2
//   receive        AB                 A                  B            CD
//   after decode   add into acc       add into out       copy to out  copy to out
// Only the first three stages encode. The last exchange forwards the two
// independently encoded quarters, each with its original format and raw tail.
template <typename T>
static void butterfly_four(Handle& h, const T* input, T* output, size_t bytes, int pieces,
                           cudaStream_t stream, int grid) {
  int r = h.rank;
  const char* in = reinterpret_cast<const char*>(input);
  char* out = reinterpret_cast<char*>(output);
  const int far_peer = r ^ 2;
  begin(h, stream);
  for (int stage = 0; stage < 3; ++stage)
    for (int p = 0; p < pieces; ++p) {
      int slot = stage * pieces + p;
      bool half = stage == 0;
      int peer = r ^ (half ? 2 : 1);
      ipc::ButterflyStep step(ipc::ByteSpan{0, bytes}.split(p, pieces, 512), r, stage, 512);
      auto tx = step.send, rx = step.recv;
      // Both half stages use disjoint halves; both quarter stages use disjoint quarters.
      size_t bank = half ? 0 : h.capacity;
      char* packed = h.slab[r] + h.capacity + bank + tx.offset;
      char* remote = h.slab[peer] + 3 * h.capacity + bank + tx.offset;
      const char* received = h.slab[r] + 3 * h.capacity + bank + rx.offset;
      const char* source = stage == 0 ? in : stage == 1 ? h.acc() : out;
      if (stage > 0)
        ck(cudaStreamWaitEvent(h.notify, h.copied[slot - pieces]));
      encode(h, slot, source + tx.offset, packed, tx.bytes);
      transfer(h, peer, slot, packed, remote, tx.bytes, h.outgoing(slot));
      // Send our encoded owner quarter to both partners while it is ready.
      // On the far rank this lands outside the half used by its stage-0 receive.
      if (stage == 2)
        push(h, far_peer, 3 * pieces + p, packed, h.slab[far_peer] + 3 * h.capacity + tx.offset,
             tx.bytes, h.outgoing(slot));
      char* dest = (stage == 0 ? h.acc() : out) + rx.offset;
      if (stage < 2)
        receive<T>(h, dest, source + rx.offset, received, rx.bytes, h.incoming(r, slot), grid);
      else
        receive<T, false>(h, dest, nullptr, received, rx.bytes, h.incoming(r, slot), grid);
      if (stage < 2)
        ck(cudaEventRecord(h.copied[slot], h.decode));
    }
  forward_quarters(h, out, bytes, pieces, grid, 2, 4, 3);
  join(h, stream);
}

static void begin_gather(Handle& h, const char* in, char* out, size_t bytes, int pieces,
                         cudaStream_t stream) {
  begin(h, stream);
  ck(cudaMemcpyAsync(out + h.rank * bytes, in, bytes, cudaMemcpyDeviceToDevice, h.decode));
  for (int p = 0; p < pieces; ++p) {
    auto span = ipc::ByteSpan{0, bytes}.split(p, pieces, 512);
    encode(h, p, in + span.offset, h.acc() + span.offset, span.bytes);
    ck(cudaEventRecord(h.ready[p], h.notify));
  }
}

// Bank zero holds the local image. Received images stay in their hop's bank
// until the next collective, so the copy and decode streams can read independently.
// LOSSLESS_RING AllGather at TP8. Each rank sends to its next neighbor.
//   bank on R0     0   1   2   3   4   5   6   7
//   source rank    0   7   6   5   4   3   2   1
//   hop 1: R7's shard -> R0.bank[1] -> decode into R0.out[7]
//   hop 2:               R0.bank[1] -> R1, forwarding R7's encoded bytes
// Each source encodes once. The hop determines the bank and the source rank
// determines the output slot. Both forwarding and decoding wait for metadata.
static void gather_ring_hop(Handle& h, char* out, size_t bytes, int pieces, int grid, int hop,
                            int next, int owner, int src_bank) {
  for (int p = 0; p < pieces; ++p) {
    const int slot = hop * pieces + p;
    const auto span = ipc::ByteSpan{0, bytes}.split(p, pieces, 512);
    const size_t src = src_bank * h.capacity + span.offset, dst = (hop + 1) * h.capacity + span.offset;
    auto* meta = src_bank ? h.incoming(h.rank, (src_bank - 1) * pieces + p) : h.outgoing(p);
    if (src_bank)
      wait_payload<<<1, 1, 0, h.copy>>>(meta, h.epoch(), h.flags);
    else
      ck(cudaStreamWaitEvent(h.copy, h.ready[p]));
    push(h, next, slot, h.acc() + src, h.slab[next] + dst, span.bytes, meta);
    receive<__nv_bfloat16, false>(h, out + owner * bytes + span.offset, nullptr, h.acc() + dst,
                                  span.bytes, h.incoming(h.rank, slot), grid);
  }
}

static void gather_ring(Handle& h, char* out, size_t bytes, int pieces, int grid) {
  const int next = (h.rank + 1) % h.world;
  for (int hop = 0; hop < h.world - 1; ++hop) {
    const int owner = (h.rank - hop - 1 + h.world) % h.world;
    gather_ring_hop(h, out, bytes, pieces, grid, hop, next, owner, hop);
  }
}

// LOSSLESS_RECURSIVE_DOUBLING AllGather at TP8. R0 tracks the source of each wire image.
//   [0] --^4--> [0,4] --^2--> [0,4,2,6] --^1--> receive [1,5,3,7]
//   final source    1   5   3   7     -> decode into out[1], out[5], out[3], out[7]
//   receive bank    4   5   4   5
// Final-stage receives need only decoding, so two banks can serve four sources.
static void gather_doubling(Handle& h, char* out, size_t bytes, int pieces, int grid) {
  const int r = h.rank;
  int owners[8] = {r};
  const int inboxes = h.world == 8 ? 2 : 1;
  for (int mask = h.world / 2, width = 1; mask; mask >>= 1, width *= 2) {
    const int peer = r ^ mask;
    for (int i = 0; i < width; ++i) {
      owners[width + i] = owners[i] ^ mask;
      const int bank = width + (mask == 1 ? i % inboxes : i);
      for (int p = 0; p < pieces; ++p) {
        auto span = ipc::ByteSpan{0, bytes}.split(p, pieces, 512);
        const int slot = (width + i - 1) * pieces + p;
        const auto* src = h.acc() + i * h.capacity + span.offset;
        auto* meta = i ? h.incoming(r, (i - 1) * pieces + p) : h.outgoing(p);
        if (i)
          wait_payload<<<1, 1, 0, h.copy>>>(meta, h.epoch(), h.flags);
        else
          ck(cudaStreamWaitEvent(h.copy, h.ready[p]));
        // A final-stage receive slot becomes writable once its previous
        // occupant was decoded on the destination (independent of local skew).
        if (mask == 1 && i >= inboxes)
          // At TP8, i=2 reuses peer bank 4. Wait until the peer has decoded piece p from i=0.
          wait<<<1, 1, 0, h.copy>>>(h.flags.at(peer, 1 + (i - inboxes) * pieces + p), h.epoch(),
                                    h.flags);
        size_t offset = bank * h.capacity + span.offset;
        push(h, peer, slot, src, h.slab[peer] + offset, span.bytes, meta);
        if (mask != 1)
          continue;
        if (i)
          receive<__nv_bfloat16, false>(h, out + owners[i] * bytes + span.offset, nullptr, src,
                                        span.bytes, meta, grid);
        receive<__nv_bfloat16, false>(h, out + owners[width + i] * bytes + span.offset, nullptr,
                                      h.acc() + offset, span.bytes, h.incoming(r, slot), grid);
        if (i + inboxes < width)
          publish<<<1, 1, 0, h.decode>>>(h.flags.at(r, 1 + i * pieces + p), h.epoch());
      }
    }
  }
}

// Internal schedule definitions share this handle and the existing wire protocol.
#include "pcie_comm/comm/pcie_ipc_lossless_islands.cuh"

static int64_t workspace_size(int64_t max_numel, int64_t world, Operation op) {
  require(world == 2 || world == 4 || world == 8, "invalid lossless CE world");
  const int factor = 2 * payload_banks(world, op);
  require(max_numel > 0 && max_numel % 8 == 0 && max_numel <= (INT64_MAX - 32768) / factor,
          "invalid lossless capacity");
  return factor * max_numel + 32768;
}

int64_t pipeline_workspace_size(int64_t max_numel, int64_t world) {
  return workspace_size(max_numel, world, Operation::Reduce);
}

int64_t gather_workspace_size(int64_t max_numel, int64_t world) {
  return workspace_size(max_numel, world, Operation::GatherDoubling);
}

int64_t gather_ring_workspace_size(int64_t max_numel, int64_t world) {
  return workspace_size(max_numel, world, Operation::GatherRing);
}

int64_t pipeline_flag_bytes(int64_t world) {
  require(world == 2 || world == 4 || world == 8, "invalid lossless CE world");
  return (world * RANK_SLOTS + 1) * SLOT_BYTES;
}

static int64_t init(tvm::ffi::Array<int64_t> ptrs, int64_t rank, int64_t max_numel,
                    tvm::ffi::String path, Operation layout) {
  require(rank >= 0 && rank < int64_t(ptrs.size()), "invalid rank");
  workspace_size(max_numel, ptrs.size(), layout);
  auto h = std::make_unique<Handle>();
  h->layout = layout;
  h->rank = rank;
  h->world = ptrs.size();
  h->capacity = max_numel * 2;
  ck(cudaGetDevice(&h->device));
  int sms = 0;
  ck(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, h->device));
  h->wait_grid_limit = std::max(1, sms / 4);
  ck(codec::encoder_grid_limit<false>(h->device, &h->encoder_limit));
  if (h->world == 8 && (layout == Operation::Reduce || layout == Operation::GatherRing))
    ck(codec::encoder_grid_limit<true>(h->device, &h->narrow_encoder_limit));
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
  ck(cudaMemset(h->slab[rank], 0, h->metadata_offset() + 32768));
  ck(cudaStreamCreateWithFlags(&h->copy, cudaStreamNonBlocking));
  ck(cudaStreamCreateWithFlags(&h->notify, cudaStreamNonBlocking));
  auto event = [](cudaEvent_t* e) { ck(cudaEventCreateWithFlags(e, cudaEventDisableTiming)); };
  ck(cudaStreamCreateWithFlags(&h->decode, cudaStreamNonBlocking));
  ck(cudaStreamCreateWithFlags(&h->finish, cudaStreamNonBlocking));
  event(&h->prefix_done);
  event(&h->finish_done);
  event(&h->decode_done);
  event(&h->fork);
  event(&h->copy_done);
  event(&h->notify_done);
  for (int k = 0; k < MAX_STEPS; ++k) {
    event(&h->copied[k]);
    event(&h->ready[k]);
  }
  return reinterpret_cast<int64_t>(h.release());
}

int64_t pipeline_init(tvm::ffi::Array<int64_t> ptrs, int64_t rank, int64_t max_numel,
                      tvm::ffi::String path) {
  return init(ptrs, rank, max_numel, path, Operation::Reduce);
}

int64_t gather_init(tvm::ffi::Array<int64_t> ptrs, int64_t rank, int64_t max_numel,
                    tvm::ffi::String path) {
  return init(ptrs, rank, max_numel, path, Operation::GatherDoubling);
}

int64_t gather_ring_init(tvm::ffi::Array<int64_t> ptrs, int64_t rank, int64_t max_numel,
                         tvm::ffi::String path) {
  return init(ptrs, rank, max_numel, path, Operation::GatherRing);
}

void enable_fused_wait(int64_t handle) {
  reinterpret_cast<Handle*>(handle)->fuse_wait = true;
}

void pipeline_dispose(int64_t handle) {
  auto* h = reinterpret_cast<Handle*>(handle);
  ffi::CUDADeviceGuard guard(h->device);
  delete h;
}

static void collective(int64_t handle, TensorView input, TensorView output, int64_t config,
                       Operation op) {
  auto& h = *reinterpret_cast<Handle*>(handle);
  const bool island_ar = op == Operation::IslandReduce || op == Operation::IslandReduceStaggered ||
                         op == Operation::IslandReduceNarrow;
  const bool relay = op == Operation::GatherRelayOne || op == Operation::GatherRelayTwo;
  const bool rotating = op == Operation::GatherRotatingRing || op == Operation::GatherRotatingRingNarrow;
  const bool all_gather = op != Operation::Reduce && !island_ar;
  require(!(relay || island_ar || rotating) || h.world == 8, "island schedule requires TP8");
  ffi::CUDADeviceGuard guard(input.device().device_id);
  require(input.device().device_id == h.device && output.device().device_id == h.device,
          "lossless device mismatch");
  require(
      h.layout == op || (island_ar && h.layout == Operation::Reduce) ||
          (relay && (h.layout == Operation::GatherDoubling || h.layout == Operation::GatherRing)) ||
          (h.layout == Operation::GatherRing && (op == Operation::GatherDoubling || rotating)),
      "incompatible lossless workspace layout");
  require(input.IsContiguous() && output.IsContiguous() &&
              input.numel() == output.numel() / (all_gather ? h.world : 1) &&
              (!all_gather || output.numel() % h.world == 0),
          "invalid lossless input/output sizes, layout or workspace");
  auto type = encode_dlpack_dtype(input.dtype());
  require(type == encode_dlpack_dtype(output.dtype()) && type == bfloat16_code,
          "lossless supports BF16 only");
  int pieces = int(config % 128), grid = int(config / 128);
  require(pieces > 0 && (pieces & (pieces - 1)) == 0 &&
              pieces <= (h.world == 2   ? 64
                         : h.world == 4 ? 16
                                        : 4),
          "invalid lossless piece count");
  require(grid >= 4 && grid <= 2048, "invalid lossless reduction grid");
  size_t count = input.numel(), bytes = count * 2;
  require(count > 0 && bytes <= h.capacity && count % 8 == 0,
          "unsupported lossless shape/capacity");
  uintptr_t x = reinterpret_cast<uintptr_t>(input.data_ptr()),
            y = reinterpret_cast<uintptr_t>(output.data_ptr());
  require(x + bytes <= y || y + size_t(output.numel()) * 2 <= x,
          "lossless input/output must not overlap");
  auto stream = get_stream(input.device());
  // Used only when enqueueing encoder launches and fixed-prefix copies. All
  // device work carries its own mode/prefix, including already-queued work.
  h.narrow = op == Operation::IslandReduceNarrow || op == Operation::GatherRotatingRingNarrow;
  if (all_gather) {
    auto* out = static_cast<char*>(output.data_ptr());
    begin_gather(h, static_cast<const char*>(input.data_ptr()), out, bytes, pieces, stream);
    if (relay)
      gather_relay(h, out, bytes, pieces, grid, op == Operation::GatherRelayTwo);
    else if (rotating)
      gather_rotating_ring(h, out, bytes, pieces, grid);
    else if (op == Operation::GatherRing)
      gather_ring(h, out, bytes, pieces, grid);
    else
      gather_doubling(h, out, bytes, pieces, grid);
    join(h, stream);
  } else {
    auto* in = static_cast<const nv_bfloat16*>(input.data_ptr());
    auto* out = static_cast<nv_bfloat16*>(output.data_ptr());
    if (island_ar)
      island_reduce(h, reinterpret_cast<const char*>(in), reinterpret_cast<char*>(out), bytes,
                    pieces, grid, op == Operation::IslandReduceStaggered, stream);
    else if (h.world == 4)
      butterfly_four(h, in, out, bytes, pieces, stream, grid);
    else
      exchange(h, in, out, bytes, pieces, stream, grid);
  }
  ck(cudaPeekAtLastError());
}

template <Operation Schedule>
void run_schedule(int64_t handle, TensorView input, TensorView output, int64_t config) {
  collective(handle, input, output, config, Schedule);
}

void pipeline_all_reduce(int64_t handle, TensorView input, TensorView output, int64_t config) {
  collective(handle, input, output, config, Operation::Reduce);
}

void pipeline_all_gather(int64_t handle, TensorView input, TensorView output, int64_t config) {
  collective(handle, input, output, config, Operation::GatherDoubling);
}

void pipeline_all_gather_ring(int64_t handle, TensorView input, TensorView output, int64_t config) {
  collective(handle, input, output, config, Operation::GatherRing);
}

tvm::ffi::Array<int64_t> pipeline_stats(int64_t handle) {
  (void)handle;
  return {0, 0, 0, 0};
}

tvm::ffi::Array<int64_t> pipeline_codec_modes(int64_t handle, int64_t pieces) {
  auto& h = *reinterpret_cast<Handle*>(handle);
  int slots = (h.layout != Operation::Reduce || h.world == 2 ? 1 : h.world == 8 ? 4 : 3) * pieces;
  require(slots > 0 && slots <= 64, "invalid stats piece count");
  std::vector<int32_t> values(slots);
  ck(cudaMemcpy(values.data(), h.validity(), slots * 4, cudaMemcpyDeviceToHost));
  int64_t counts[3] = {0, 0, 0};
  for (auto value : values) {
    if (value == -1)
      continue;
    if (value == int(codec::narrow::kMode))
      value = 1;  // Keep the public (raw, compact, pooled) diagnostic ABI.
    require(value >= 0 && value <= 2, "invalid codec mode");
    ++counts[value];
  }
  return {counts[0], counts[1], counts[2]};
}

tvm::ffi::Array<int64_t> pipeline_codec_stats(int64_t handle, int64_t pieces) {
  auto counts = pipeline_codec_modes(handle, pieces);
  return {counts[1] + counts[2], counts[0] + counts[1] + counts[2]};
}
}  // namespace pcie_comm_mean_pooled_ce

TVM_FFI_DLL_EXPORT_TYPED_FUNC(pipeline_workspace_size,
                              pcie_comm_mean_pooled_ce::pipeline_workspace_size);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(pipeline_flag_bytes, pcie_comm_mean_pooled_ce::pipeline_flag_bytes);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(pipeline_init, pcie_comm_mean_pooled_ce::pipeline_init);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(enable_fused_wait, pcie_comm_mean_pooled_ce::enable_fused_wait);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(pipeline_dispose, pcie_comm_mean_pooled_ce::pipeline_dispose);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(pipeline_all_reduce, pcie_comm_mean_pooled_ce::pipeline_all_reduce);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(pipeline_stats, pcie_comm_mean_pooled_ce::pipeline_stats);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(pipeline_codec_stats, pcie_comm_mean_pooled_ce::pipeline_codec_stats);

TVM_FFI_DLL_EXPORT_TYPED_FUNC(pipeline_codec_modes, pcie_comm_mean_pooled_ce::pipeline_codec_modes);

TVM_FFI_DLL_EXPORT_TYPED_FUNC(pipeline_all_gather, pcie_comm_mean_pooled_ce::pipeline_all_gather);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(gather_init, pcie_comm_mean_pooled_ce::gather_init);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(gather_workspace_size,
                              pcie_comm_mean_pooled_ce::gather_workspace_size);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(pipeline_all_gather_ring,
                              pcie_comm_mean_pooled_ce::pipeline_all_gather_ring);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(gather_ring_init, pcie_comm_mean_pooled_ce::gather_ring_init);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(gather_ring_workspace_size,
                              pcie_comm_mean_pooled_ce::gather_ring_workspace_size);

TVM_FFI_DLL_EXPORT_TYPED_FUNC(
    island_reduce,
    pcie_comm_mean_pooled_ce::run_schedule<pcie_comm_mean_pooled_ce::Operation::IslandReduce>);

TVM_FFI_DLL_EXPORT_TYPED_FUNC(island_reduce_staggered,
                              pcie_comm_mean_pooled_ce::run_schedule<
                                  pcie_comm_mean_pooled_ce::Operation::IslandReduceStaggered>);

TVM_FFI_DLL_EXPORT_TYPED_FUNC(
    island_gather_one,
    pcie_comm_mean_pooled_ce::run_schedule<pcie_comm_mean_pooled_ce::Operation::GatherRelayOne>);

TVM_FFI_DLL_EXPORT_TYPED_FUNC(
    island_gather_two,
    pcie_comm_mean_pooled_ce::run_schedule<pcie_comm_mean_pooled_ce::Operation::GatherRelayTwo>);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(
    rotating_ring_gather,
    pcie_comm_mean_pooled_ce::run_schedule<pcie_comm_mean_pooled_ce::Operation::GatherRotatingRing>);

TVM_FFI_DLL_EXPORT_TYPED_FUNC(
    island_reduce_narrow,
    pcie_comm_mean_pooled_ce::run_schedule<pcie_comm_mean_pooled_ce::Operation::IslandReduceNarrow>);

TVM_FFI_DLL_EXPORT_TYPED_FUNC(
    rotating_ring_gather_narrow,
    pcie_comm_mean_pooled_ce::run_schedule<pcie_comm_mean_pooled_ce::Operation::GatherRotatingRingNarrow>);
