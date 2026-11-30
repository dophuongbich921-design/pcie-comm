#pragma once

#include "pcie_ipc_all_reduce.cuh"

namespace pcie_comm::comm::pcie_ipc {

// One CTA enters per rank. Its slot initializers and previous-call stream
// work must be visible before a peer is allowed to write a new generation.
template <typename Flags>
__device__ inline void grant_peers(Flags flags, uint32_t* epoch, int rank) {
  __syncthreads();
  if (threadIdx.x == 0) {
    const auto next = ++*epoch;
    store_release_i32(flags.at(rank, 0), static_cast<int32_t>(next));
  }
  __syncthreads();
  const int peer = threadIdx.x;
  if (peer < flags.world && peer != rank) {
    const int32_t target = static_cast<int32_t>(*epoch);
    while (!generation_reached(load_acquire_i32(flags.at(peer, 0)), target)) {
      if (load_acquire_i32(flags.error()))
        asm volatile("trap;");
      __nanosleep(200);
    }
  }
}

}  // namespace pcie_comm::comm::pcie_ipc
