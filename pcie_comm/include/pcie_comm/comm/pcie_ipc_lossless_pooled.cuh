#pragma once
#include "pcie_comm/comm/pcie_ipc_lossless_codec.cuh"

// GPU-only second chance for an otherwise raw piece. The proven compact path
// stays first; only a rejected piece is scanned for a more robust exponent base.
namespace pcie_comm_mean_pooled {
constexpr int kRobustBytes = 404;

__device__ inline unsigned warp_sum(unsigned value) {
  for (int delta = 16; delta; delta >>= 1)
    value += __shfl_down_sync(0xffffffffu, value, delta);
  return value;
}

__device__ inline unsigned exponent_code(unsigned exponent, unsigned base) {
  return exponent == 0 ? 0 : exponent >= base && exponent < base + 14 ? exponent - base + 1 : 15;
}

__global__ void begin_retry(int32_t* mode, int32_t* retry, int32_t* used) {
  *mode = *mode ? 1 : 0;
  *retry = *mode == 0;
  *used = 0;
}

__global__ void analyze(const uint16_t* input, uint8_t* packed, const int32_t* mode, int32_t* retry,
                        int32_t* used, int blocks) {
  if (*mode != 0)
    return;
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

__global__ void finish_retry(int32_t* mode, const int32_t* retry) {
  if (*mode == 0)
    *mode = *retry ? 2 : 0;
}

__global__ void pack_robust(const uint16_t* input, uint8_t* packed, const int32_t* mode,
                            int blocks) {
  if (*mode != 2)
    return;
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

inline void encode(const uint16_t* input, uint8_t* packed, int32_t* mode, int32_t* retry,
                   int blocks, cudaStream_t stream) {
  pcie_comm_lossless_mean_codec::pack<<<blocks, 256, 0, stream>>>(input, packed, mode, blocks);
  auto* used = reinterpret_cast<int32_t*>(packed + size_t(blocks) * kRobustBytes);
  begin_retry<<<1, 1, 0, stream>>>(mode, retry, used);
  analyze<<<min(blocks, 256), 256, 0, stream>>>(input, packed, mode, retry, used, blocks);
  finish_retry<<<1, 1, 0, stream>>>(mode, retry);
  pack_robust<<<min(blocks, 256), 256, 0, stream>>>(input, packed, mode, blocks);
}
}  // namespace pcie_comm_mean_pooled
