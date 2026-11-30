// Partition whole transport units evenly. Only the last span can have a raw tail.
#pragma once
#include <cstddef>

namespace pcie_comm::comm::pcie_ipc {
struct ByteSpan {
  size_t offset, bytes;

  // With 512 B codec alignment, splitting 1040 B in two gives [0,512) and [512,1040).
  // The last piece carries the 16 B raw tail. When full units are fewer than pieces,
  // some pieces are empty. All ranks still handshake using the same piece indices.
  ByteSpan split(int index, int count, size_t alignment) const {
    const size_t units = bytes / alignment;
    auto boundary = [&](int i) -> size_t {
      if (i == count)
        return bytes;
      return ((units / count) * i + (units % count) * i / count) * alignment;
    };
    const size_t start = boundary(index);
    return {offset + start, boundary(index + 1) - start};
  }
};

// A piece contains a complete butterfly. The two half exchanges bracket
// the two quarter exchanges. Peers compute complementary send/receive spans.
struct ButterflyStep {
  ByteSpan send, recv;

  ButterflyStep(ByteSpan piece, int rank, int stage, size_t alignment) {
    const bool half = stage == 0 || stage == 3;
    const int count = half ? 2 : 4;
    const int own = half ? rank / 2 : rank;
    const int peer = own ^ 1;
    send = piece.split(stage < 2 ? peer : own, count, alignment);
    recv = piece.split(stage < 2 ? own : peer, count, alignment);
  }
};
}  // namespace pcie_comm::comm::pcie_ipc
