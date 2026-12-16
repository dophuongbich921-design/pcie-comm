#pragma once

#include "pcie_comm/comm/pcie_ipc_common.cuh"

namespace pcie_comm::comm::pcie_ipc::lossless_push {

constexpr uint32_t kRawTile = 0xffffffffu;

__device__ __forceinline__ uint32_t nonzero_pair(uint32_t magnitude) {
  return ((magnitude + 0x7fff7fffu) >> 15) & 0x00010001u;
}

template <bool Sum>
__device__ __forceinline__ uint32_t pack_bf16_pair(uint32_t raw, uint32_t& invalid) {
  const uint32_t magnitude = raw & 0x7fff7fffu;
  const uint32_t sign = (raw >> 4) & 0x08000800u;
  if constexpr (Sum) {
    const uint32_t mask = nonzero_pair(magnitude) * 0xffffu;
    const uint32_t shifted = (magnitude | 0x80008000u) - 0x39803980u;
    invalid |= (shifted | (shifted - 0x00010001u)) & mask & 0x78007800u;
    return (shifted & mask & 0x07ff07ffu) | sign;
  }
  const uint32_t shifted = (magnitude | 0x80008000u) - 0x39003900u;
  invalid |= shifted & 0x78007800u;
  return (shifted & 0x07ff07ffu) | sign;
}

template <bool Sum>
__device__ __forceinline__ uint32_t unpack_bf16_pair(uint32_t packed) {
  const uint32_t code = packed & 0x07ff07ffu;
  const uint32_t bias = Sum ? nonzero_pair(code) * 0x3980u : 0x39003900u;
  return (code + bias) | ((packed & 0x08000800u) << 4);
}

template <bool Sum = false>
__device__ __forceinline__ uint4 encode_tile(uint4 raw, bool& compact) {
  uint32_t invalid = 0;
  const uint32_t first = pack_bf16_pair<Sum>(raw.x, invalid);
  const uint32_t second = pack_bf16_pair<Sum>(raw.y, invalid);
  const uint32_t third = pack_bf16_pair<Sum>(raw.z, invalid);
  const uint32_t last = pack_bf16_pair<Sum>(raw.w, invalid);
  const uint4 wire =
      make_uint4(first | ((last & 0x000f000fu) << 12), second | ((last & 0x00f000f0u) << 8),
                 third | ((last & 0x0f000f00u) << 4), 0);
  compact = __all_sync(0xffffffffu, invalid == 0 && ((threadIdx.x & 31) || wire.x != kRawTile));
  return compact ? wire : raw;
}

template <bool Sum = false>
__device__ __forceinline__ uint4 decode_tile(uint4 wire, bool compact) {
  if (!compact)
    return wire;
  const uint32_t last = ((wire.x >> 12) & 0x000f000fu) | ((wire.y >> 8) & 0x00f000f0u) |
                        ((wire.z >> 4) & 0x0f000f00u);
  return make_uint4(unpack_bf16_pair<Sum>(wire.x), unpack_bf16_pair<Sum>(wire.y),
                    unpack_bf16_pair<Sum>(wire.z), unpack_bf16_pair<Sum>(last));
}

struct TileView {
  uint32_t* data;
  uint32_t* spill;

  __device__ __forceinline__ void store(uint4 wire, bool compact) const {
    if (!compact) {
      if ((threadIdx.x & 31) == 0) {
        common::store_global_u32(spill, wire.x);
        wire.x = kRawTile;
      }
      common::store_global_u32(data + 96, wire.w);
    }
    common::store_global_u32(data, wire.x);
    common::store_global_u32(data + 32, wire.y);
    common::store_global_u32(data + 64, wire.z);
  }

  __device__ __forceinline__ uint4 load(bool& compact) const {
    uint4 wire = make_uint4(common::load_global_u32(data), common::load_global_u32(data + 32),
                            common::load_global_u32(data + 64), 0);
    compact = __shfl_sync(0xffffffffu, wire.x, 0) != kRawTile;
    if (!compact) {
      wire.w = common::load_global_u32(data + 96);
      if ((threadIdx.x & 31) == 0)
        wire.x = common::load_global_u32(spill);
    }
    return wire;
  }

  template <bool Sum = false>
  __device__ __forceinline__ uint4 unpack() const {
    bool compact;
    const uint4 wire = load(compact);
    return decode_tile<Sum>(wire, compact);
  }
};

__device__ __forceinline__ TileView tile_view(uint4* staging, int64_t capacity, int dst, int src,
                                              int64_t pack) {
  const int64_t spill_stride = (capacity / 8) & ~int64_t{7};
  uint4* overflow = staging + dst * capacity + src * spill_stride;
  uint4* tile = staging + src * capacity + (pack & ~int64_t{31});
  return {reinterpret_cast<uint32_t*>(tile) + (threadIdx.x & 31),
          reinterpret_cast<uint32_t*>(overflow) + pack / 32};
}

}
