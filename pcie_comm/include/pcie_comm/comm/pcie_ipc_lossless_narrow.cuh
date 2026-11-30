#pragma once
#include <cuda_runtime.h>
#include <stdint.h>

namespace pcie_comm_narrow_codec {
// Narrow exponent format: seven consecutive exponent values and one escape.
// Every original BF16 sign and mantissa remains in the low-byte array. Eight
// 32-element stripes store their exponent codes as three uint32 bit planes.
// A 12-byte record header holds the base, seven exclusive stripe exception
// counts, and this tile's offset into the piece-local exponent-byte pool.
constexpr unsigned kMode = 4;  // 3 is the receiver's uncommitted sentinel.
constexpr unsigned kRecordBytes = 364, kPoolBudget = 12;
constexpr unsigned kWireBytes = kRecordBytes + kPoolBudget;

__device__ inline unsigned warp_sum(unsigned v) {
#if __CUDA_ARCH__ >= 800
  return __reduce_add_sync(0xffffffffu, v);
#else
  for (int i = 16; i; i >>= 1)
    v += __shfl_xor_sync(0xffffffffu, v, i);
  return v;
#endif
}

__device__ inline void pack(const uint16_t* input, uint8_t* wire, int blocks, int* valid) {
  const unsigned lane = threadIdx.x & 31;
  const unsigned worker = blockIdx.x * 8 + threadIdx.x / 32;
  // Each warp has its own contiguous run of tiles and exception reservoir;
  // no global atomic allocation. Sufficient tiles per worker smooth outliers.
  const unsigned workers = min(gridDim.x * 8u, max(1u, unsigned(blocks) / 32));
  if (worker >= workers)
    return;
  if (size_t(blocks) * kPoolBudget > UINT32_MAX) {
    if (!lane)
      atomicExch(valid, 0);
    return;
  }
  const size_t lo = (size_t(blocks) * worker) / workers;
  const size_t hi = (size_t(blocks) * (worker + 1)) / workers;
  const size_t limit = hi * kPoolBudget;
  size_t cursor = lo * kPoolBudget;
  uint8_t* pool = wire + size_t(blocks) * kRecordBytes;
  for (size_t tile = lo; tile < hi; ++tile) {
    uint16_t word[8];
    unsigned stat = 0;
#pragma unroll
    for (unsigned s = 0; s < 8; ++s) {
      word[s] = input[tile * 256 + 32 * s + lane];
      const unsigned e = (word[s] >> 7) & 255;
      if (e && e != 255)
        stat += (1u << 16) + e;
    }
    stat = warp_sum(stat);
    const unsigned count = stat >> 16;
    const int mean = count ? int((stat & 65535) / count) : 0;
    const unsigned a = min(249, max(0, mean - 3));
    const unsigned b = min(249, max(0, mean - 4));
    unsigned errors = 0;
#pragma unroll
    for (unsigned s = 0; s < 8; ++s) {
      const unsigned e = (word[s] >> 7) & 255;
      errors += unsigned(e - a >= 7) + (unsigned(e - b >= 7) << 16);
    }
    errors = warp_sum(errors);
    const unsigned base = (errors & 65535) <= (errors >> 16) ? a : b;
    uint8_t* rec = wire + tile * kRecordBytes;
    const size_t start = cursor;
    // Gather the 24 ballot words into 24 lanes; one coalesced write stores all
    // three planes of eight stripes rather than 24 independent leader writes.
    uint32_t plane = 0;
    uint8_t prefix = uint8_t(base);
    if (!lane)
      *reinterpret_cast<uint32_t*>(rec + 8) = uint32_t(start);
#pragma unroll
    for (unsigned s = 0; s < 8; ++s) {
      const unsigned e = (word[s] >> 7) & 255, code = min(7u, e - base);
      const unsigned p0 = __ballot_sync(0xffffffffu, code & 1);
      const unsigned p1 = __ballot_sync(0xffffffffu, code & 2);
      const unsigned p2 = __ballot_sync(0xffffffffu, code & 4);
      const unsigned mask = p0 & p1 & p2;
      if (lane / 3 == s)
        plane = lane % 3 == 0 ? p0 : lane % 3 == 1 ? p1 : p2;
      if (s && lane == s)
        prefix = uint8_t(cursor - start);
      rec[12 + 32 * s + lane] = uint8_t((word[s] & 127u) | ((word[s] >> 8) & 128u));
      if (code == 7) {
        const size_t pos = cursor + __popc(mask & ((1u << lane) - 1u));
        if (pos < limit)
          pool[pos] = uint8_t(e);
      }
      cursor += __popc(mask);
    }
    if (lane < 8)
      rec[lane] = prefix;
    if (lane < 24)
      reinterpret_cast<uint32_t*>(rec + 268)[lane] = plane;
    if (cursor > limit) {
      if (!lane)
        atomicExch(valid, 0);
      return;
    }
  }
}

__device__ inline uint4 decode8(const uint8_t* wire, size_t tile, unsigned lane, size_t blocks) {
  const uint8_t* rec = wire + tile * kRecordBytes;
  const unsigned s = lane >> 5, start = lane & 31, base = rec[0];
  const uint32_t* bits = reinterpret_cast<const uint32_t*>(rec + 268) + s * 3;
  const unsigned b0 = bits[0], b1 = bits[1], b2 = bits[2];
  const unsigned escape = b0 & b1 & b2;
  const uint32_t* low = reinterpret_cast<const uint32_t*>(rec + 12 + lane);
  const uint8_t* exceptions = nullptr;
  if ((escape >> start) & 255u) {
    const auto pos = *reinterpret_cast<const uint32_t*>(rec + 8);
    exceptions = wire + blocks * kRecordBytes + pos + (s ? rec[s] : 0)
                 + __popc(escape & ((1u << start) - 1u));
  }
  uint32_t pairs[4];
#pragma unroll
  for (unsigned j = 0; j < 4; ++j) {
    uint32_t pair = 0;
#pragma unroll
    for (unsigned k = 0; k < 2; ++k) {
      const unsigned n = 2 * j + k, bit = start + n;
      const unsigned code = ((b0 >> bit) & 1) | (((b1 >> bit) & 1) << 1) | (((b2 >> bit) & 1) << 2);
      const unsigned exp = code == 7 ? *exceptions++ : base + code;
      const unsigned sm = (low[n / 4] >> (8 * (n % 4))) & 255;
      pair |= (((sm & 128u) << 8) | (exp << 7) | (sm & 127u)) << (16 * k);
    }
    pairs[j] = pair;
  }
  return make_uint4(pairs[0], pairs[1], pairs[2], pairs[3]);
}
}  // namespace pcie_comm_narrow_codec
