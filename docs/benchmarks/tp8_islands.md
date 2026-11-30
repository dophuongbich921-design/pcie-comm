# TP8 compressed collectives across two four-GPU islands

Both schedules require BF16 and verified single-host placement with ranks 0–3 on one island and 4–7 on the other. The public AllReduce and AllGather tuners compare them with existing tactics. The ordered topology and new candidate set are reflected in their tune caches.

## A1: local butterfly and one cross-island owner exchange

The following shows one symmetric path. Each rank owns one quarter after the two local reductions. The other island computes the matching quarter independently. Each addition rounds to BF16 in this tree.

```mermaid
flowchart LR
    L["Island 0: ranks 0–3"] --> LR0["XOR 2: reduce half"]
    R["Island 1: ranks 4–7"] --> RR0["XOR 2: reduce half"]
    LR0 --> LR1["XOR 1: reduce owner quarter"]
    RR0 --> RR1["XOR 1: reduce owner quarter"]
    LR1 --> X["XOR 4: exchange matching quarters and add"]
    RR1 --> X
    X --> G["Encode each final quarter once"]
    G --> N["Deliver to both local partners"]
    N --> F["Forward received wire image; decode into output"]
```

The simultaneous schedule is `LOSSLESS_ISLAND` (AR ID 10). In `LOSSLESS_ISLAND_STAGGERED` (ID 11), pairs 0↔4 and 1↔5 finish their owner exchanges before pairs 2↔6 and 3↔7 cross. A receiver waits for the original format and epoch of each quarter. Local decoding and forwarding can read it independently. This uses the existing TP8 codec allocation of four input capacities plus 32 KiB per rank.

For equal quarters and equal compression ratio, write `B` for the logical BF16 input and `W` for its encoded size. Entries below count payload only.

| Per call | XOR 4/2/1 | A1 |
|---|---:|---:|
| Across the socket boundary, per direction summed over ranks | 4W | W |
| Sent per rank | 3W | 1.75W |
| Encoder input per rank | 3B | 1.25B |
| Decoded per rank | 3B | 1.75B |
| Added per rank | 3B | B |

A1 encodes the outbound half, sibling quarter, cross-island owner quarter and final quarter. Its last half travels as two independent, already encoded quarters. A1 has one more encode launch per piece than XOR while processing fewer bytes. Odd block counts, raw tails, pooled/raw fallback, doorbells and short-piece CE padding can change the exact on-wire count.

## A2: local rings, bridge injection and forwarding

Each island runs a three-hop local ring. In four injection waves a bridge forwards one encoded local shard per direction. The receiving bridge decodes locally and injects that wire image into its three-hop island ring. The schedules interleave these stages with piece-level dependencies.

```mermaid
flowchart LR
    I0["Local ring: 0 → 1 → 2 → 3 → 0"] --> B1["Bridge R1"]
    I0 --> B3["Bridge R3"]
    I1["Local ring: 4 → 5 → 6 → 7 → 4"] --> B5["Bridge R5"]
    I1 --> B7["Bridge R7"]
    B1 <-->|"Odd local owners"| B5
    B3 <-->|"Even local owners"| B7
    B1 --> D0["Forward around island 0 and decode"]
    B3 --> D0
    B5 --> D1["Forward around island 1 and decode"]
    B7 --> D1
```

The single-bridge schedule uses 3↔4 (AG ID 5). The dual-bridge schedule above uses 1↔5 and 3↔7 (ID 6). Four banks hold local-island wire images. Two banks alternate remote waves. A receiver acknowledges a reusable bank after its local decode and its outgoing copy, including any raw suffix, have finished. The dedicated relay allocation is six shard capacities plus 32 KiB per rank. The ordinary AllGather workspace still allocates eight capacities to support switching to the seven-hop ring in the same workspace.

On an ordered TP8 ring with equal wire images, each cross-island edge carries seven shards. Either relay carries four per direction, one per source on the opposite island. This saves 42.9% of cross-island payload. The single bridge sends 11 shard-equivalents in total from its GPU (3 local circulation + 4 crossing + 4 injected forwards). Each dual-bridge GPU sends 9 (3 + 2 + 4). A 64 MiB compact shard occupies 49.5 MiB. At the PCIe Gen4 x16 theoretical unidirectional limit of about 31.5 GB/s, those egress loads alone take at least 18.12 ms and 14.83 ms, before protocol overhead. [PCI-SIG bandwidth table](https://pcisig.com/sites/default/files/files/PCIe_Specification_Webinar_Rev%206_FINAL.pdf)

## Measurements and use

Measurements used eight L40S GPUs, PCIe Gen4 x16, four GPUs per socket, independent FP32 normal samples cast to BF16 (seed 1234 + rank), two pieces and a decode grid of 64. Each point is the maximum rank median over 11 CUDA Graph replays, four calls per replay. The timing includes encoding, handshakes, all transfers and decoding. AllReduce was checked against an FP32 sum with a dtype-dependent error bound; AllGather was checked bitwise against NCCL. Stress validation also checked the expected BF16 reduction tree and mixed all three wire modes across replays.

| Schedule | 1 MiB | 16 MiB | 64 MiB |
|---|---:|---:|---:|
| LOSSLESS_CODEC | 0.269 ms | 2.936 ms | 11.787 ms |
| LOSSLESS_ISLAND | 0.201 ms | 1.297 ms | 5.144 ms |
| LOSSLESS_ISLAND_STAGGERED | 0.234 ms | 1.516 ms | 5.964 ms |
| LOSSLESS_RING | 0.435 ms | 4.337 ms | 17.096 ms |
| LOSSLESS_RECURSIVE_DOUBLING | 0.450 ms | 5.121 ms | 20.188 ms |
| LOSSLESS_RELAY_ONE | 0.765 ms | 7.762 ms | 30.843 ms |
| LOSSLESS_RELAY_TWO | 0.689 ms | 6.518 ms | 24.752 ms |

At 64 MiB all encoder outputs in the fixed-configuration run used compact mode. The byte ledger is computed from the schedule and wire format; the timing harness records mode counts and elapsed time. Testing a separate CUDA copy and publication stream for bridge traffic took 27.39 ms for the dual relay at 64 MiB and two pieces. The shipped relay shares the CE queue with local sends.

Use the general workspaces with `tune()` for device-specific selection. To use a dedicated codec workspace on an ordered TP8 group:

```python
ar = LosslessAllReduceWorkspace(group, max_numel, schedule="island")
ag = LosslessAllGatherWorkspace(group, max_local_numel, schedule="relay_two")
```

The alternate names are `island_staggered` and `relay_one`. Each rank must select the same schedule and collectively destroy the workspace after use. Passing no schedule preserves the original standalone behavior.

```bash
torchrun --standalone --nproc-per-node=8 benchmarks/bench_tp8_islands.py \
  --mib 1 16 64 --pieces 1 2 4 --grids 64 --json measurements.json
```
