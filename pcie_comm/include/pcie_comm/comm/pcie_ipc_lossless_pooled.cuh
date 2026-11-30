#pragma once
#include <algorithm>
#include <cooperative_groups.h>
#include "pcie_comm/comm/pcie_ipc_lossless_codec.cuh"
#include "pcie_comm/comm/pcie_ipc_lossless_narrow.cuh"

// GPU-only second chance for an otherwise raw piece. The proven compact path
// stays first; only a rejected piece is scanned for a more robust exponent base.
namespace pcie_comm_mean_pooled {
namespace narrow = pcie_comm_narrow_codec;
constexpr int kRobustBytes = 404;

__device__ inline unsigned warp_sum(unsigned value) {
  for (int delta = 16; delta; delta >>= 1)
    value += __shfl_down_sync(0xffffffffu, value, delta);
  return value;
}

__device__ inline unsigned exponent_code(unsigned exponent, unsigned base) {
  return exponent == 0 ? 0 : exponent >= base && exponent < base + 14 ? exponent - base + 1 : 15;
}

// Per-slot state is reset by the collective's epoch kernel before the stream fork.
struct RetryState {
  int32_t compact, robust, used;
};

struct alignas(8) CodecMeta {
  uint32_t mode, epoch;
};

static_assert(sizeof(CodecMeta) == 8);

constexpr int kMetaStride = 128;

__device__ inline void analyze(const uint16_t* input, uint8_t* packed, int32_t* retry,
                               int32_t* used, int blocks) {
  const unsigned t = threadIdx.x, lane = t & 31, warp = t >> 5;
  __shared__ unsigned enabled, maxima[8], statistics[8], counts[2][8], bases[2];
  for (size_t block = blockIdx.x; block < size_t(blocks); block += gridDim.x) {
    if (t == 0) {
      unsigned value;
      asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(value) : "l"(retry) : "memory");
      enabled = value;
    }
    __syncthreads();
    if (!enabled)
      return;
    unsigned exponent = (input[block * 256 + t] >> 7) & 255;
    unsigned maximum = pcie_comm_lossless_mean_codec::warp_max(exponent == 255 ? 0 : exponent);
    unsigned statistic = warp_sum(exponent > 0 && exponent < 255 ? (1u << 16) | exponent : 0);
    if (lane == 0) {
      maxima[warp] = maximum;
      statistics[warp] = statistic;
    }
    __syncthreads();
    if (warp == 0) {
      maximum = pcie_comm_lossless_mean_codec::warp_max(lane < 8 ? maxima[lane] : 0);
      statistic = warp_sum(lane < 8 ? statistics[lane] : 0);
      if (lane == 0) {
        bases[0] = unsigned(max(1, min(241, int(maximum) - 13)));
        unsigned count = statistic >> 16;
        int mean = count ? int((statistic & 65535) / count) : 1;
        bases[1] = unsigned(max(1, min(241, mean - 9)));
      }
    }
    __syncthreads();
    unsigned mask0 = __ballot_sync(0xffffffffu, exponent_code(exponent, bases[0]) == 15);
    unsigned mask1 = __ballot_sync(0xffffffffu, exponent_code(exponent, bases[1]) == 15);
    if (lane == 0) {
      counts[0][warp] = __popc(mask0);
      counts[1][warp] = __popc(mask1);
    }
    __syncthreads();
    if (t == 0) {
      unsigned count0 = 0, count1 = 0;
      for (int w = 0; w < 8; ++w) {
        count0 += counts[0][w];
        count1 += counts[1][w];
      }
      unsigned count = min(count0, count1);
      unsigned offset = count ? atomicAdd(used, int(count)) : 0;
      uint8_t* dst = packed + block * 392;
      dst[0] = uint8_t(bases[count1 < count0]);
      dst[1] = 0;
      reinterpret_cast<uint16_t*>(dst + 2)[0] = uint16_t(count);
      reinterpret_cast<uint32_t*>(dst + 388)[0] = offset;
      if (offset + count > size_t(blocks) * 6)
        atomicExch(retry, 0);
    }
    __syncthreads();
  }
}

__device__ inline void pack_robust(const uint16_t* input, uint8_t* packed, int blocks) {
  const unsigned t = threadIdx.x, lane = t & 31, warp = t >> 5;
  __shared__ unsigned counts[8];
  __shared__ uint8_t codes[256];
  for (size_t block = blockIdx.x; block < size_t(blocks); block += gridDim.x) {
    unsigned base = packed[block * 392];
    uint16_t word = input[block * 256 + t];
    unsigned exponent = (word >> 7) & 255;
    unsigned code = exponent_code(exponent, base);
    codes[t] = uint8_t(code);
    unsigned mask = __ballot_sync(0xffffffffu, code == 15);
    if (lane == 0)
      counts[warp] = __popc(mask);
    __syncthreads();
    unsigned prefix = __popc(mask & ((1u << lane) - 1));
    for (unsigned w = 0; w < warp; ++w)
      prefix += counts[w];
    uint8_t* dst = packed + block * 392;
    dst[4 + t] = uint8_t((word & 127u) | ((word >> 8) & 128u));
    if (t < 128)
      dst[260 + t] = codes[2 * t] | (codes[2 * t + 1] << 4);
    if (code == 15) {
      unsigned offset = reinterpret_cast<const uint32_t*>(dst + 388)[0];
      reinterpret_cast<uint16_t*>(packed + size_t(blocks) * 392)[offset + prefix] =
          uint16_t((t << 8) | exponent);
    }
    if (t == 0) {
      unsigned count = 0;
      for (int w = 0; w < 8; ++w)
        count += counts[w];
      if (count != reinterpret_cast<const uint16_t*>(dst + 2)[0])
        asm volatile("trap;");
    }
    __syncthreads();
  }
}

__device__ inline uint16_t decode(const uint8_t* piece, size_t block_index, unsigned lane,
                                  size_t blocks, unsigned mode) {
  if (mode != 2)
    return pcie_comm_lossless_mean_codec::decode(piece + block_index * 396, lane);
  const uint8_t* block = piece + block_index * 392;
  unsigned low = block[4 + lane];
  unsigned code = (block[260 + lane / 2] >> (4 * (lane & 1))) & 15;
  unsigned exponent = code == 0 ? 0 : unsigned(block[0]) + code - 1;
  if (code == 15) {
    unsigned count = reinterpret_cast<const uint16_t*>(block + 2)[0];
    unsigned offset = reinterpret_cast<const uint32_t*>(block + 388)[0];
    const uint16_t* exceptions = reinterpret_cast<const uint16_t*>(piece + blocks * 392);
    // Warp-prefix allocation preserves lane order within each block's pool.
    // Binary search also handles the supported 256-exception block efficiently.
    unsigned lo = 0, hi = count;
    while (lo < hi) {
      unsigned mid = (lo + hi) / 2;
      if ((exceptions[offset + mid] >> 8) < lane)
        lo = mid + 1;
      else
        hi = mid;
    }
    if (lo == count)
      asm volatile("trap;");
    unsigned pair = exceptions[offset + lo];
    if ((pair >> 8) != lane)
      asm volatile("trap;");
    exponent = pair & 255;
  }
  return uint16_t(((low & 128) << 8) | (exponent << 7) | (low & 127));
}

// A wire image is complete codec blocks followed immediately by unencoded
// residual elements. Raw fallback keeps the original contiguous byte layout.
__host__ __device__ inline size_t wire_bytes(size_t bytes, unsigned mode) {
  if (!mode)
    return bytes;
  const size_t record = mode == narrow::kMode ? narrow::kWireBytes
                        : mode == 2           ? kRobustBytes
                                              : pcie_comm_lossless_mean_codec::kBytes;
  return bytes / 512 * record + bytes % 512;
}

__device__ inline uint32_t raw_word(const char* p, size_t i) {
  if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0)
    return reinterpret_cast<const uint32_t*>(p)[i];
  const auto* words = reinterpret_cast<const uint16_t*>(p);
  return uint32_t(words[2 * i]) | (uint32_t(words[2 * i + 1]) << 16);
}

__device__ inline uint4 load16(const char* p) {
  if ((reinterpret_cast<uintptr_t>(p) & 15) == 0)
    return *reinterpret_cast<const uint4*>(p);
  return make_uint4(raw_word(p, 0), raw_word(p, 1), raw_word(p, 2), raw_word(p, 3));
}

__device__ inline void store16(char* p, uint4 v) {
  if ((reinterpret_cast<uintptr_t>(p) & 15) == 0) {
    *reinterpret_cast<uint4*>(p) = v;
  } else {
    const uint32_t words[] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      auto* dst = reinterpret_cast<uint16_t*>(p) + 2 * j;
      dst[0] = uint16_t(words[j]);
      dst[1] = uint16_t(words[j] >> 16);
    }
  }
}

// Wire boundaries are word aligned, but a 396B or 404B block need not end on a
// vector boundary. Peel at most three words on either side of the aligned body.
__device__ inline void copy_wire(char* dst, const char* src, size_t bytes) {
  if (!bytes)
    return;
  const size_t tid = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = size_t(gridDim.x) * blockDim.x;
  const size_t align = (-reinterpret_cast<uintptr_t>(dst)) & 15;
  const size_t head = align < bytes ? align : bytes;
  const size_t body = (bytes - head) & ~size_t(15);
  if (tid < head / 4)
    reinterpret_cast<uint32_t*>(dst)[tid] = raw_word(src, tid);
  for (size_t i = tid; i < body / 16; i += stride)
    reinterpret_cast<uint4*>(dst + head)[i] = load16(src + head + i * 16);
  if (tid < (bytes - head - body) / 4)
    reinterpret_cast<uint32_t*>(dst + head + body)[tid] = raw_word(src + head + body, tid);
}

__device__ inline void piece_sync() {
  if (gridDim.x == 1)
    __syncthreads();
  else
    cooperative_groups::this_grid().sync();
}

// Each piece publishes one mode. piece_sync lets every CTA see the same decision.
//   all full blocks fit the four-exception limit -> mode 1 (396 B per block)
//   a narrow schedule uses mode 4 if its pools fit; otherwise it also retries pooled
//   otherwise, exceptions fit the shared pool    -> mode 2 (pooled)
//   otherwise                                    -> mode 0 (copy the whole piece raw)
// Mode 2 stores [392 B records][shared exception pool]. The pool holds six entries
// per block on average, so one block can use another's spare capacity. Both
// compressed modes append the final partial block (under 512 B) verbatim.
template <bool Narrow>
__global__ void encode_piece(const char* raw, char* packed, size_t bytes, int32_t* valid,
                             RetryState* state, CodecMeta* outgoing, const uint32_t* epoch) {
  const int blocks = bytes / 512;
  const auto* input = reinterpret_cast<const uint16_t*>(raw);
  auto* wire = reinterpret_cast<uint8_t*>(packed);
  unsigned mode = 0;
  if (blocks) {
    if constexpr (Narrow) {
      narrow::pack(input, wire, blocks, &state->compact);
    } else {
      for (int block = blockIdx.x; block < blocks; block += gridDim.x) {
        pcie_comm_lossless_mean_codec::pack_block(
            input + size_t(block) * 256, wire + size_t(block) * pcie_comm_lossless_mean_codec::kBytes,
            &state->compact);
        __syncthreads();  // Per-block shared scratch can now be reused.
      }
    }
    piece_sync();
    mode = state->compact ? (Narrow ? narrow::kMode : 1u) : 0u;
    if (!mode) {
      analyze(input, wire, &state->robust, &state->used, blocks);
      piece_sync();
      if (state->robust) {
        mode = 2;
        pack_robust(input, wire, blocks);
      }
    }
  }
  // Complete the local wire image, including raw fallback or an unencoded tail.
  const size_t tail = mode ? bytes % 512 : bytes;
  copy_wire(packed + wire_bytes(bytes, mode) - tail, raw + bytes - tail, tail);
  if (!blockIdx.x && !threadIdx.x) {
    *valid = mode;
    *outgoing = {mode, *epoch};
  }
}

template <bool Narrow>
inline cudaError_t encoder_grid_limit(int device, int* limit) {
  int cooperative = 0;
  cudaError_t status = cudaDeviceGetAttribute(&cooperative, cudaDevAttrCooperativeLaunch, device);
  *limit = 1;
  if (status != cudaSuccess || !cooperative)
    return status;
  int sms = 0, active = 0;
  status = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
  if (status != cudaSuccess)
    return status;
  status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, encode_piece<Narrow>, 256, 0);
  if (status == cudaSuccess)
    *limit = std::max(1, sms * active / 2);  // Leave room for concurrent peer waits.
  return status;
}

template <bool Narrow>
inline cudaError_t encode(const char* raw, char* packed, size_t bytes, int32_t* valid,
                          RetryState* state, CodecMeta* outgoing, const uint32_t* epoch, int limit,
                          cudaStream_t stream) {
  // The narrow kernel packs eight independent tiles per CTA, with bounded
  // private reservoirs averaging at least 32 tiles per worker on large pieces.
  const size_t blocks = bytes / 512;
  const size_t ctas = Narrow ? (blocks + 255) / 256 : blocks;
  const int grid = std::max(1, int(std::min(ctas, size_t(limit))));
  if (grid == 1) {
    encode_piece<Narrow><<<1, 256, 0, stream>>>(raw, packed, bytes, valid, state, outgoing, epoch);
    return cudaPeekAtLastError();
  }
  void* args[] = {&raw, &packed, &bytes, &valid, &state, &outgoing, &epoch};
  return cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(encode_piece<Narrow>), grid, 256, args,
                                     0, stream);
}

__device__ inline uint4 decode16(const uint8_t* wire, size_t i, size_t bytes, unsigned mode) {
  const size_t offset = 16 * i;
  const size_t full = bytes - bytes % 512;
  if (!mode || offset >= full) {
    const size_t pos = mode ? wire_bytes(full, mode) + (offset - full) : offset;
    return load16(reinterpret_cast<const char*>(wire + pos));
  }
  const size_t block_index = i / 32;
  const unsigned lane = (i % 32) * 8;
  if (mode == narrow::kMode)
    return narrow::decode8(wire, block_index, lane, full / 512);
  const uint8_t* block = wire + block_index * (mode == 2 ? 392 : 396);
  // The 396B record stride only guarantees word alignment. Eight adjacent
  // elements share one nibble word and two sign/mantissa words.
  const uint32_t codes = *reinterpret_cast<const uint32_t*>(block + 260 + lane / 2);
  const uint32_t* low = reinterpret_cast<const uint32_t*>(block + 4 + lane);
  const unsigned base = block[0];
  uint32_t pairs[4];
#pragma unroll
  for (unsigned j = 0; j < 4; ++j) {
    uint32_t pair = 0;
#pragma unroll
    for (unsigned k = 0; k < 2; ++k) {
      const unsigned n = 2 * j + k;
      const unsigned sm = (low[n / 4] >> (8 * (n % 4))) & 255;
      const unsigned code = (codes >> (4 * n)) & 15;
      const unsigned exponent = code ? base + code - 1 : 0;
      uint16_t bits = ((sm & 128) << 8) | (exponent << 7) | (sm & 127);
      if (code == 15)
        bits = decode(wire, block_index, lane + n, bytes / 512, mode);
      pair |= uint32_t(bits) << (16 * k);
    }
    pairs[j] = pair;
  }
  return make_uint4(pairs[0], pairs[1], pairs[2], pairs[3]);
}
}  // namespace pcie_comm_mean_pooled
