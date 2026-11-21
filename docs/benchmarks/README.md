# Benchmark Results

All measurements below were collected on a single **8× NVIDIA L40S** node (Ada Lovelace SM89, PCIe Gen4 x16, two 4-GPU NUMA islands: GPU 0–3 on Socket 0, GPU 4–7 on Socket 1; PIX within island, SYS across islands; CUDA Graph replay).

To reproduce on your own hardware, run [`benchmarks/bench_collectives.py`](../../benchmarks/bench_collectives.py).

---

## 1. Multi-Tier AllReduce Crossover & 1D Envelope Autotuner

![Multi-Tier AllReduce Latency & 1D Envelope Crossover](ar_crossover_tp4.svg)

Across 8 KiB – 256 MiB, no single collective algorithm dominates:
- **≤ 10 KiB**: `v0 UNSTAGED` minimizes kernel launch and staging overhead (**2.89 µs** on TP4, **4.29 µs** on TP8).
- **16 KiB – 1 MiB**: `v1 STAGED` exploits direct P2P writes into staged IPC buffers (**3.93 µs @ 32 KiB** on TP4).
- **1.5 MiB – 2 MiB**: `v2 STAGED_RING` balances latency and ring bandwidth (**159.7 µs @ 2 MiB**).
- **3 MiB – 64 MiB**: `v4 CE_RING` / `v7 CE_BUTTERFLY` offloads transfers to GPU Copy Engines (**17.2 GB/s** payload bandwidth on TP4, **12.6 GB/s** on TP8).
- **≥ 4 MiB (BF16 normal)**: `v9 LOSSLESS_CODEC` compresses exponent windows on-the-fly, achieving up to **1.26×** lower latency than the best non-codec transport.

### TP4 Pipelined BF16 AllReduce Latency (µs)

| Payload | `v0 UNSTAGED` | `v1 STAGED` | `v2 STAGED_RING` | `v4 CE_RING` | `v7 CE_BUTTERFLY` | `v9 LOSSLESS_CODEC` | Winner |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 8 KiB | **2.9** | 3.1 | 16.5 | 76.4 | 75.0 | 88.0 | `v0` |
| 16 KiB | 3.9 | **3.4** | 17.3 | 76.7 | 75.4 | 85.3 | `v1` |
| 32 KiB | 5.9 | **3.9** | 18.7 | 77.4 | 76.0 | 85.9 | `v1` |
| 64 KiB | 9.9 | **5.7** | 20.8 | 78.7 | 77.1 | 87.3 | `v1` |
| 128 KiB | 18.0 | **10.1** | 25.9 | 82.0 | 80.6 | 92.8 | `v1` |
| 256 KiB | 34.9 | **18.8** | 34.6 | 88.2 | 87.4 | 98.6 | `v1` |
| 512 KiB | 68.7 | **36.7** | 52.4 | 105.0 | 101.1 | 107.3 | `v1` |
| 1 MiB | 138.0 | **82.7** | 87.8 | 132.1 | 122.4 | 127.2 | `v1` |
| 2 MiB | 280.6 | 186.4 | **159.7** | 194.6 | 172.5 | 175.1 | `v2` |
| 4 MiB | 579.6 | 404.5 | 304.1 | 274.4 | 290.8 | **262.1** | `v9` |
| 8 MiB | 1,162.2 | 840.7 | 589.8 | 516.1 | 534.5 | **454.7** | `v9` |
| 16 MiB | 2,356.2 | 1,733.6 | 1,181.7 | 1,000.4 | 1,019.9 | **839.7** | `v9` |
| 32 MiB | 4,919.3 | 3,463.2 | 2,365.4 | 1,970.2 | 1,996.8 | **1,626.1** | `v9` |
| 64 MiB | 9,956.4 | 7,041.0 | 4,845.6 | 3,904.5 | 3,941.3 | **3,161.1** | `v9` |
| 128 MiB | — | 14,355.5 | 10,334.2 | 7,784.4 | — | **6,201.3** | `v9` |
| 256 MiB | — | 28,403.7 | 20,720.6 | 15,529.0 | — | **12,295.2** | `v9` |

### 1D Envelope Autotuner vs Static Heuristic Seed

A static threshold heuristic (`T = 32 KiB`) suffers severe regret whenever hardware crossovers shift:
- **TP4**: Static seed incurs up to **5.25×** regret at 32 KiB (20.6 µs vs 3.9 µs) and **1.72×** at 64 MiB (6.73 ms vs 3.90 ms without codec; **2.12×** vs codec).
- **TP8**: Static seed incurs up to **8.21×** regret at 32 KiB (43.3 µs vs 5.3 µs) and **1.68×** at 64 MiB (8.95 ms vs 5.33 ms).
- **1D Envelope Autotuner**: Discovers exact hardware crossovers automatically via sparse anchor sweeps and secant bisection, keeping worst-case regret within **≤ 1.06×** (TP4) / **≤ 1.17×** (TP8).

---

## 2. Small-Payload (Decode) AllReduce vs NCCL 2.32.3

![Small-Payload AllReduce vs NCCL](small_msg_vs_nccl.svg)

On latency-sensitive LLM decode payloads (8 KiB – 1 MiB), `pcie-comm`'s direct SM IPC kernels (`UNSTAGED` / `STAGED`) bypass NCCL's host/ring launch overhead, delivering **1.9×–2.8×** speedup on TP2/TP4 and **up to 7.79×** on dual-island TP8:

| Payload | TP2 NCCL (µs) | TP2 `pcie-comm` (µs) | TP2 Gain | TP4 NCCL (µs) | TP4 `pcie-comm` (µs) | TP4 Gain | TP8 NCCL (µs) | TP8 `pcie-comm` (µs) | TP8 Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 KiB | 6.28 | **2.26** | **2.78×** | 8.73 | **3.23** | **2.71×** | 36.76 | **4.72** | **7.79×** |
| 16 KiB | 6.92 | **2.71** | **2.55×** | 9.58 | **3.67** | **2.61×** | 38.33 | **5.10** | **7.51×** |
| 32 KiB | 8.44 | **3.40** | **2.48×** | 10.46 | **4.16** | **2.51×** | 41.65 | **5.99** | **6.95×** |
| 64 KiB | 11.68 | **4.69** | **2.49×** | 14.43 | **7.21** | **2.00×** | 45.82 | **7.71** | **5.95×** |
| 128 KiB | 17.21 | **7.30** | **2.36×** | 23.42 | **10.22** | **2.29×** | 95.59 | **12.38** | **7.72×** |
| 256 KiB | 28.74 | **12.77** | **2.25×** | 40.91 | **18.73** | **2.18×** | 125.54 | **23.03** | **5.45×** |
| 512 KiB | 44.68 | **23.68** | **1.89×** | 71.26 | **36.52** | **1.95×** | 179.78 | **48.97** | **3.67×** |
| 1 MiB | 68.13 | **45.25** | **1.51×** | 99.58 | **79.21** | **1.26×** | 347.84 | **120.37** | **2.89×** |

---

## 3. Large-Tensor Lossless AllReduce vs Tuned NCCL

![Large-Tensor Lossless Codec vs Tuned NCCL](lossless_vs_nccl.svg)

Measured on **8× NVIDIA L40S** against **NCCL 2.32.3+cuda12.9** (tuned CTA counts with pre-registered buffers) over **3 independent process groups × 21 rounds** (4 AllReduce calls per CUDA Graph; full encode + transport + decode + reduction timed end-to-end):

| Input | TP | Payload / Rank | Tuned NCCL (ms) | Baseline `pcie-comm` (ms) | Lossless Codec (ms) | vs NCCL Latency Drop | Speedup vs NCCL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `normal` | 2 | 256 MiB | 11.388 | 12.179 | **8.818** | **-22.57%** | **1.29×** |
| `normal` | 2 | 512 MiB | 22.790 | 24.434 | **17.362** | **-23.82%** | **1.31×** |
| `normal` | 2 | 768 MiB | 34.141 | 36.688 | **25.887** | **-24.18%** | **1.32×** |
| `normal` | 2 | 1 GiB | 45.508 | 48.945 | **34.437** | **-24.33%** | **1.32×** |
| `normal` | 4 | 256 MiB | 16.919 | 16.497 | **12.924** | **-23.61%** | **1.31×** |
| `normal` | 4 | 512 MiB | 33.802 | 33.141 | **25.557** | **-24.39%** | **1.32×** |
| `normal` | 4 | 768 MiB | 50.711 | 50.419 | **38.285** | **-24.50%** | **1.32×** |
| `normal` | 4 | 1 GiB | 67.601 | 67.349 | **50.934** | **-24.65%** | **1.33×** |
| `normal` | 8 | 256 MiB | 20.496 | 21.240 | **16.006** | **-21.91%** | **1.28×** |
| `normal` | 8 | 512 MiB | 40.973 | 42.388 | **31.347** | **-23.49%** | **1.31×** |
| `normal` | 8 | 768 MiB | 61.450 | 63.736 | **46.762** | **-23.90%** | **1.31×** |
| `normal` | 8 | 1 GiB | 81.863 | 85.354 | **62.488** | **-23.67%** | **1.31×** |
| `outliers` | 2 | 1 GiB | 45.589 | 48.944 | **34.810** | **-23.64%** | **1.31×** |
| `outliers` | 4 | 1 GiB | 67.564 | 67.343 | **51.653** | **-23.55%** | **1.31×** |
| `outliers` | 8 | 1 GiB | 81.898 | 85.470 | **62.860** | **-23.25%** | **1.30×** |

- `normal`: per-rank independent standard normal BF16 tensors regenerated every round.
- `outliers`: standard normal BF16 with aligned high-exponent outlier (`0x5f80`) injected into element 0 of every 256-element block.

---

## 4. Distribution Sensitivity & Scope Disclosure

The lossless codec preserves every input bit identically (zero quantization, zero precision drop), but its speedup depends on the exponent distribution of the tensor:

| Distribution (TP4, 32 MiB) | Codec Latency | Best Non-Codec Transport | Codec Speedup | Compressed Pieces |
| --- | ---: | ---: | ---: | ---: |
| BF16 `randn` | 1,626.1 µs | 1,970.2 µs (`v4`) | **1.21×** | 100% |
| BF16 `uniform` | 1,624.1 µs | 1,970.2 µs (`v4`) | **1.21×** | 100% |
| BF16 `zeros` | 1,625.1 µs | 1,970.2 µs (`v4`) | **1.21×** | 100% |
| BF16 `wide` (full exponent span) | 2,156.5 µs | 1,970.2 µs (`v4`) | 0.91× (raw fallback) | 0% |

- **FP16** and **wide-exponent** tensors typically fall back to raw transmission (within ~1–2% of NCCL on 256–512 MiB).
- Because `v9 LOSSLESS_CODEC` competes directly against non-codec transports in `ws.tune()`, the autotuner automatically avoids selecting it on workloads or hardware where it does not win.
- Always benchmark with representative model activations/gradients before enabling `LosslessAllReduceWorkspace` explicitly.
