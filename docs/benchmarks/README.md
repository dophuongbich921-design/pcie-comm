# Performance chart methodology

For the **2026-12-13 TP4/TP8 inference sweep**, see [tuned AllReduce and AllGather vs NCCL](inference_push.md). That report uses **full output bytes** for AllGather, unlike the older charts below.

The README charts use NVIDIA L40S GPUs connected by PCIe Gen4 x16, with four GPUs per NUMA island. TP2 and TP4 run within one island. TP8 spans both. Measurements used PyTorch 2.13.0+cu129 and NCCL 2.29.7. Each rank generated an independent BF16 input using `torch.randn` with seed `1234 + rank`. Payload sizes refer to the input on each GPU. For AllGather, each rank receives an output of that size multiplied by the number of ranks.

## Timing and verification

Each point reports the slowest rank’s median CUDA Graph replay time divided by the number of collective calls in the graph. All implementations at a given size received the same input. AllReduce outputs were checked against an FP32 sum before and after timing. AllGather outputs were checked bit for bit in rank order.

- **AllReduce crossover and small messages.** Each configuration used 15 measured replays, with 16 calls per graph through 1 MiB, four through 16 MiB and one for larger inputs. The black curve connects the fastest measured pcie-comm configuration at each size. The v6 curve takes the best of one, two or four pieces.
- **Small AllGather.** Each configuration used 15 measured replays of 16 calls. Blue bars show the fastest measured pcie-comm configuration. The labels give NCCL latency divided by pcie-comm latency.
- **Large tensors.** Both collectives used 11 measured replays of four calls. The NCCL bar takes the best of its default, one-CTA and two-CTA settings with registered input and output buffers. Codec measurements include encoding, transfer and decoding. These historical TP8 panels show raw transport and NCCL. They predate the pure-PCIe compressed TP8 collectives.

## Pure-PCIe TP8 compressed AllGather

On coe-11 (two four-GPU L40S islands), both schedules used identical BF16 normal inputs, two pieces per shard and a decode grid of 64. The reference used the CE ring from commit `162ddcd` with its world-size checks and peer-pointer array extended to eight ranks for this comparison. Each output was checked bit for bit. The times below are the maximum across ranks of the median of 11 CUDA Graph replays, with four AllGather calls per replay.

| Local shard per rank | Seven-hop CE ring | Three-stage CE recursive doubling |
| ---: | ---: | ---: |
| 1 MiB | 0.363 ms | 0.678 ms |
| 16 MiB | 4.300 ms | 5.344 ms |
| 64 MiB | 16.912 ms | 20.276 ms |

For a 64 MiB shard, GPU staging per rank was 512 MiB + 32 KiB for the reference and 384 MiB + 32 KiB for recursive doubling. The latter sends four compressed shards per direction across the island boundary. Its end-to-end latency was higher at all three measured sizes.

For benchmark commands, supported operations and CLI size conventions, see the [collective benchmark guide](../../benchmarks/README.md).

## Lossless transport A/B on L40S, 2026-11-24

Both builds used the same eight L40S GPUs, with four GPUs per socket, driver 570.124.06, NVCC 12.8.93 and PyTorch 2.13.0+cu126. Input sizes are local to each rank. The fixed-configuration benchmark used four calls per graph, four warmup replays and 15 timed replays. Each process reported the maximum of the rank medians. For the TP4 normal-input table below, each value is the median of three such process runs with the baseline and new build interleaved. Inputs came from independent FP32 normal samples converted to BF16, seeded with 1234 + rank.

| TP4 AllReduce, 4 pieces, grid 128 | Before (µs) | After (µs) |
| --- | ---: | ---: |
| 512 KiB | 240.38 | 158.72 |
| 1 MiB | 279.55 | 173.82 |
| 4 MiB | 452.35 | 320.00 |
| 16 MiB | 1080.57 | 899.58 |
| 64 MiB | 3474.94 | 3513.86 |

The TP4 owner forwards its encoded quarter and the partner quarter in their original formats. In the four-piece runs this produced 12 encodes per rank, down from 16. A separate run with uniformly random BF16 bit patterns exercised raw fallback at every encode. At 64 MiB the fixed four-piece call took 4.888 ms versus 4.527 ms before. Large fixed-configuration gains depended on topology and data. On normal 64 MiB shards, TP2 AllReduce improved from 2.380 to 2.227 ms and TP4 AllGather took 6.887 ms versus 6.756 ms before.

The separate TP4 graph-profiler sweep screened valid tactics and timed survivors (10 warmup calls, 50 measured calls). At 1 MiB the best measured uncompressed tactic took 81.2 µs and the best codec tactic took 146.5 µs. At 4 MiB they took 292.2 and 294.2 µs. At 6 MiB the codec won with 384.6 µs versus 419.5 µs. At 64 MiB the best measured codec changed from two pieces/grid 64 at 3.476 ms to two pieces/grid 128 at 3.419 ms. These points apply to this fabric, data and launch mode.

The bounded wait/decode experiment passed the mixed-mode correctness stress. In an intermediate four-piece TP4 build, enabling it took 1189 µs at 1 MiB and separate waiting took 175 µs. Standalone workspaces expose the experiment with `fuse_wait=True`. The default keeps the separate wait. For mode coverage, the stress driver checks raw, compact and pooled images, changes payloads between replays, and perturbs rank arrival order.

The [TP8 comparison table](tp8_tuned_vs_nccl.csv) records the selected AllReduce and AllGather tactics and their timings against default NCCL.

The [TP8 rotating-ring measurements](tp8_rotating_ring/README.md) compare seven-round single-peer schedules and include the autotuned 64 MiB result.

The [large eager TP8 measurements](tp8_large_eager/README.md) time one direct AR or AG call through completion, compare both measurement orders, and record the actual tactics selected and reloaded.
