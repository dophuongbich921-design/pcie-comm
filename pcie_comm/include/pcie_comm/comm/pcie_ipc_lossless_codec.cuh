#pragma once
#include <cuda_runtime.h>
#include <stdint.h>

namespace pcie_comm_lossless_mean_codec {
constexpr int kElements = 256, kBytes = 396, kExceptions = 4;

__device__ inline unsigned warp_max(unsigned x) {
#pragma unroll
  for (int delta = 16; delta; delta >>= 1)
    x = max(x, __shfl_down_sync(0xffffffffu, x, delta));
  return x;
}

__device__ inline unsigned warp_sum(unsigned x) {
  for (int delta = 16; delta; delta >>= 1)
    x += __shfl_down_sync(0xffffffffu, x, delta);
  return x;
}

// Compact format stores 256 BF16 elements (512 B) in one 396 B record.
//   [4 B header][256 B signs and mantissas][128 B of 4-bit exponent codes][8 B exceptions]
// Code 0 preserves exponent zero. Codes 1..14 index the exponent window.
// Code 15 restores the exponent from a (position, exponent) entry. More than
// four exceptions in a block clear the piece's compact flag to trigger a lossless fallback.
__device__ inline void pack_block(const uint16_t* input, uint8_t* dst, int32_t* valid) {
  unsigned t = threadIdx.x, lane = t & 31, warp = t >> 5;
  uint16_t word = input[t];
  unsigned exponent = (word >> 7) & 255;
  __shared__ unsigned maxima[8], statistics[8], counts[8], base;
  __shared__ unsigned candidate_counts[2][8], alternate, adaptive;
  __shared__ uint8_t codes[256];
  unsigned m = warp_max(exponent == 255 ? 0 : exponent);
  unsigned statistic = warp_sum(exponent > 0 && exponent < 255 ? (1u << 16) | exponent : 0);
  if (lane == 0) {
    maxima[warp] = m;
    statistics[warp] = statistic;
  }
  __syncthreads();
  if (warp == 0) {
    m = warp_max(lane < 8 ? maxima[lane] : 0);
    statistic = warp_sum(lane < 8 ? statistics[lane] : 0);
    if (lane == 0) {
      unsigned count = statistic >> 16;
      int mean = count ? int((statistic & 65535) / count) : 1;
      // A distant finite maximum should consume an exception slot rather than
      // move the 14-exponent window away from the bulk of the block.
      adaptive = count && int(m) > mean + 10;
      int first = adaptive ? mean - 9 : int(m) - 13;
      base = unsigned(max(1, min(241, first)));
      alternate = unsigned(max(1, min(241, mean - 10)));
    }
  }
  __syncthreads();
  if (adaptive) {
    unsigned mask0 =
        __ballot_sync(0xffffffffu, exponent != 0 && !(exponent >= base && exponent < base + 14));
    unsigned mask1 = __ballot_sync(
        0xffffffffu, exponent != 0 && !(exponent >= alternate && exponent < alternate + 14));
    if (lane == 0) {
      candidate_counts[0][warp] = __popc(mask0);
      candidate_counts[1][warp] = __popc(mask1);
    }
    __syncthreads();
    if (t == 0) {
      unsigned count0 = 0, count1 = 0;
      for (unsigned w = 0; w < 8; ++w) {
        count0 += candidate_counts[0][w];
        count1 += candidate_counts[1][w];
      }
      if (count1 < count0)
        base = alternate;
    }
    __syncthreads();
  }
  unsigned code =
      exponent == 0 ? 0 : ((exponent >= base && exponent < base + 14) ? exponent - base + 1 : 15);
  codes[t] = uint8_t(code);
  unsigned mask = __ballot_sync(0xffffffffu, code == 15);
  if (lane == 0)
    counts[warp] = __popc(mask);
  __syncthreads();
  unsigned prefix = __popc(mask & ((1u << lane) - 1));
  for (unsigned w = 0; w < warp; ++w)
    prefix += counts[w];
  dst[4 + t] = uint8_t((word & 127u) | ((word >> 8) & 128u));
  if (t < 128)
    dst[260 + t] = codes[2 * t] | (codes[2 * t + 1] << 4);
  if (code == 15 && prefix < kExceptions)
    reinterpret_cast<uint16_t*>(dst + 388)[prefix] = uint16_t((t << 8) | exponent);
  if (t == 0) {
    unsigned n = 0;
    for (int w = 0; w < 8; ++w)
      n += counts[w];
    dst[0] = uint8_t(base);
    dst[1] = uint8_t(min(n, 255u));
    dst[2] = dst[3] = 0;
    if (n > kExceptions)
      atomicExch(valid, 0);
  }
}

__global__ void pack(const uint16_t* input, uint8_t* packed, int32_t* valid, int piece_blocks) {
  auto* piece = valid + blockIdx.x / piece_blocks;
  __shared__ unsigned enabled;
  if (threadIdx.x == 0) {
    unsigned value;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(value) : "l"(piece) : "memory");
    enabled = value;
  }
  __syncthreads();
  if (enabled)
    pack_block(input + size_t(blockIdx.x) * kElements, packed + size_t(blockIdx.x) * kBytes, piece);
}

__device__ inline uint16_t decode(const uint8_t* block, unsigned lane) {
  unsigned low = block[4 + lane];
  unsigned code = (block[260 + lane / 2] >> (4 * (lane & 1))) & 15;
  unsigned exponent = code == 0 ? 0 : unsigned(block[0]) + code - 1;
  if (code == 15) {
    bool found = false;
    for (unsigned j = 0; j < block[1]; ++j) {
      unsigned pair = reinterpret_cast<const uint16_t*>(block + 388)[j];
      if ((pair >> 8) == lane) {
        exponent = pair & 255;
        found = true;
        break;
      }
    }
    if (!found)
      asm volatile("trap;");
  }
  return uint16_t(((low & 128) << 8) | (exponent << 7) | (low & 127));
}

__global__ void unpack(const uint8_t* packed, const uint16_t* raw, const int32_t* valid,
                       uint16_t* output, size_t count, int piece_blocks) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < count;
       i += gridDim.x * (size_t)blockDim.x) {
    size_t block = i / 256;
    output[i] = valid[block / piece_blocks] ? decode(packed + block * kBytes, i & 255) : raw[i];
  }
}
}  // namespace pcie_comm_lossless_mean_codec
