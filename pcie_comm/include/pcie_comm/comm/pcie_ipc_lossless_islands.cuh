// TP8 schedules for ranks [0,4) and [4,8). Included by the lossless CE module
// after its wire and stream helpers, inside pcie_comm_mean_pooled_ce.
#pragma once

static void island_reduce(Handle& h, const char* in, char* out, size_t bytes, int pieces, int grid,
                          bool stagger, cudaStream_t stream) {
  const int r = h.rank, local = r & 3;
  begin(h, stream);
  for (int stage = 0; stage < 4; ++stage) {
    const bool cross = stage == 2, gather = stage == 3;
    const int peer = r ^ (cross ? 4 : stage == 0 ? 2 : 1);
    if (cross && stagger && local >= 2) {
      for (int first = 0; first < 2; ++first)
        wait<<<1, 1, 0, h.copy>>>(h.flags.at((r & 4) + first, 1), h.epoch(), h.flags);
    }
    for (int p = 0; p < pieces; ++p) {
      const auto piece = ipc::ByteSpan{0, bytes}.split(p, pieces, 512);
      const auto owned = piece.split(local, 4, 512);
      const ipc::ButterflyStep step(piece, local, gather ? 2 : stage, 512);
      const auto tx = cross ? owned : step.send, rx = cross ? owned : step.recv;
      const int slot = stage * pieces + p;
      const char* src = stage == 0 ? in : out;
      // Bank 0's outbound half, sibling quarter and owner quarter are disjoint.
      // Bank 1 receives our half early and the opposite half during final gather.
      const size_t tx_bank = gather ? 2 : 0;
      const size_t rx_bank = cross ? 3 : stage == 0 ? 1 : 2;
      char* packed = h.slab[r] + tx_bank * h.capacity + tx.offset;
      if (stage)
        ck(cudaStreamWaitEvent(h.notify, h.copied[slot - pieces]));
      encode(h, slot, src + tx.offset, packed, tx.bytes);
      transfer(h, peer, slot, packed, h.slab[peer] + rx_bank * h.capacity + tx.offset, tx.bytes,
               h.outgoing(slot));
      const char* received = h.slab[r] + rx_bank * h.capacity + rx.offset;
      if (gather) {
        push(h, r ^ 2, 4 * pieces + p, packed, h.slab[r ^ 2] + h.capacity + tx.offset, tx.bytes,
             h.outgoing(slot));
        receive<__nv_bfloat16, false>(h, out + rx.offset, nullptr, received, rx.bytes,
                                      h.incoming(r, slot), grid);
      } else {
        // Cross exchange reads and updates the same local quarter.
        if (cross)
          ck(cudaStreamWaitEvent(h.decode, h.ready[slot]));
        receive<__nv_bfloat16>(h, out + rx.offset, src + rx.offset, received, rx.bytes,
                               h.incoming(r, slot), grid);
        ck(cudaEventRecord(h.copied[slot], h.decode));
      }
    }
    if (cross && stagger && local < 2) {
      ck(cudaEventRecord(h.copy_done, h.finish));
      ck(cudaStreamWaitEvent(h.decode, h.copy_done));
      publish<<<1, 1, 0, h.decode>>>(h.flags.at(r, 1), h.epoch());
    }
  }
  forward_quarters(h, out, bytes, pieces, grid, 3, 2, 1);
  join(h, stream);
}

// Wave q's bridge has already received the local owner q hops upstream.
// The two-bridge version sends odd owners through local rank 1, even through 3.
static int relay_gate(int island, int q, bool two) {
  return island + (two ? (q % 2 ? 3 : 1) : (island ? 0 : 3));
}

static void gather_relay(Handle& h, char* out, size_t bytes, int pieces, int grid, bool two) {
  const int r = h.rank, island = r & 4, local = r & 3, next = island + ((local + 1) & 3);
  // Banks 0..3 hold local-island images, in distance-from-owner order. A remote
  // wave uses bank 4 or 5 through all four destinations. q+2 has the same gate
  // as q and waits for each destination's decode AND outgoing suffix to retire.
  for (int tick = 0; tick < 7; ++tick) {
    if (tick < 3) {
      const int owner = island + ((local + 3 - tick) & 3);
      for (int p = 0; p < pieces; ++p) {
        const auto part = ipc::ByteSpan{0, bytes}.split(p, pieces, 512);
        const int slot = tick * pieces + p;
        auto* meta = tick ? h.incoming(r, slot - pieces) : h.outgoing(p);
        if (tick)
          wait_payload<<<1, 1, 0, h.copy>>>(meta, h.epoch(), h.flags);
        else
          ck(cudaStreamWaitEvent(h.copy, h.ready[p]));
        const size_t src = tick * h.capacity + part.offset, dst = src + h.capacity;
        push(h, next, slot, h.acc() + src, h.slab[next] + dst, part.bytes, meta);
        receive<__nv_bfloat16, false>(h, out + owner * bytes + part.offset, nullptr, h.acc() + dst,
                                      part.bytes, h.incoming(r, slot), grid);
      }
    }
    for (int q = std::max(0, tick - 3); q <= std::min(tick, 3); ++q) {
      const int step = tick - q;
      const int gate = relay_gate(island, q, two), other_gate = relay_gate(island ^ 4, q, two);
      const int receiver = island + ((gate + step) & 3);
      const bool sending = step ? next == receiver : r == gate;
      if (!sending && r != receiver)
        continue;
      const int dst = step ? next : other_gate;
      const int owner = (island ^ 4) + ((other_gate + 4 - q) & 3);
      for (int p = 0; p < pieces; ++p) {
        const auto part = ipc::ByteSpan{0, bytes}.split(p, pieces, 512);
        const int slot = (3 + q) * pieces + p;
        const size_t offset = (4 + q % 2) * h.capacity + part.offset;
        if (sending) {
          auto* meta = step ? h.incoming(r, slot)
                       : q  ? h.incoming(r, (q - 1) * pieces + p)
                            : h.outgoing(p);
          if (step || q)
            wait_payload<<<1, 1, 0, h.copy>>>(meta, h.epoch(), h.flags);
          else
            ck(cudaStreamWaitEvent(h.copy, h.ready[p]));
          if (q >= 2)
            wait<<<1, 1, 0, h.copy>>>(h.flags.at(dst, 1 + (q - 2) * pieces + p), h.epoch(),
                                      h.flags);
          const size_t src = step ? offset : q * h.capacity + part.offset;
          push(h, dst, slot, h.acc() + src, h.slab[dst] + offset, part.bytes, meta);
          if (step && q < 2) {
            ck(cudaEventRecord(h.copied[slot], h.finish));
            ck(cudaStreamWaitEvent(h.decode, h.copied[slot]));
            publish<<<1, 1, 0, h.decode>>>(h.flags.at(r, 1 + q * pieces + p), h.epoch());
          }
        }
        if (r == receiver) {
          receive<__nv_bfloat16, false>(h, out + owner * bytes + part.offset, nullptr,
                                        h.acc() + offset, part.bytes, h.incoming(r, slot), grid);
          if (step == 3 && q < 2)
            publish<<<1, 1, 0, h.decode>>>(h.flags.at(r, 1 + q * pieces + p), h.epoch());
        }
      }
    }
  }
}

// Each column is a sender's local rank. Entries are shard owners relative to
// its island (0..3 local, 4..7 remote). Every send advances one local-rank
// position. In rounds 0..3, senders 3,0,1,2 route that edge across the cut.
// Thus each direction sends each owner across exactly once in four rounds.
static void gather_rotating_ring(Handle& h, char* out, size_t bytes, int pieces, int grid) {
  static constexpr int send_owner[7][4] = {
      {0, 1, 2, 3}, {0, 0, 1, 3}, {3, 1, 0, 1}, {7, 3, 2, 2},
      {2, 4, 5, 6}, {6, 7, 4, 5}, {5, 6, 7, 4}};
  const int island = h.rank & 4, local = h.rank & 3, prev = (local + 3) & 3;
  int bank[8]{};  // Our original image is in bank 0. Each receive claims a fresh bank.
  for (int hop = 0; hop < 7; ++hop) {
    const int bridge = hop < 4 ? (hop + 3) & 3 : -1;
    const int next_island = local == bridge ? island ^ 4 : island;
    const int prev_island = prev == bridge ? island ^ 4 : island;
    const int next = next_island + ((local + 1) & 3);
    const int sending = island ^ send_owner[hop][local];
    const int receiving = prev_island ^ send_owner[hop][prev];
    gather_ring_hop(h, out, bytes, pieces, grid, hop, next, receiving, bank[sending]);
    bank[receiving] = hop + 1;
  }
}
