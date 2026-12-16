# BF16 inference collectives on PCIe: TP4 and TP8

**2026-12-13 · 8 NVIDIA L40S · PCIe Gen4 x16 · CUDA 12.9 · NCCL 2.29.7 · `randn` → BF16**

The tuned dispatcher reached **≥1.30× default NCCL on all 40 CUDA Graph points** (8 KiB–4 MiB). Its smallest margin was TP4 AllReduce at 4 MiB: 294.656 µs for NCCL vs 223.744 µs for pcie-comm. Eager calls (8–64 MiB) beat NCCL on **16/16** points; **5/16** reached 1.30×. These are collective latencies, not model throughput.

![Speedup over NCCL by operation, TP degree and message size](inference_push.svg)

Speedup is `baseline µs / tuned µs`, computed before display rounding. A 1.30× speedup means 23.1% less latency. A stricter **30% latency reduction** requires ≥1.429×: 37/40 graph points passed. At 4 MiB TP4 AllReduce, TP4 AllGather and TP8 AllReduce missed that stricter target.

| Mode | TP | Collective | ≥1.30× | Worst vs NCCL | Geo vs NCCL | Geo vs stock |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Graph | 4 | AllReduce | 10/10 | 1.317× | 2.046× | 1.092× |
| Graph | 4 | AllGather | 10/10 | 1.382× | 1.686× | 1.090× |
| Graph | 8 | AllReduce | 10/10 | 1.329× | 4.737× | 1.122× |
| Graph | 8 | AllGather | 10/10 | 1.518× | 2.866× | 1.480× |
| Eager | 4 | AllReduce | 2/4 | 1.277× | 1.303× | 1.027× |
| Eager | 4 | AllGather | 3/4 | 1.295× | 1.325× | 1.039× |
| Eager | 8 | AllReduce | 0/4 | 1.079× | 1.135× | 1.109× |
| Eager | 8 | AllGather | 0/4 | 1.198× | 1.227× | 1.099× |

The equal-weight geometric mean vs NCCL is **2.616× graph**, **1.245× eager** and **2.116× overall**. Compared with the previous **tuned** dispatcher, the corresponding ratios are 1.186×, 1.068× and **1.151×**. Of 56 points, 41 improved, 5 tied and 10 regressed. The largest regression was TP4 8 KiB AllReduce (3.840 → 4.096 µs, +6.7% latency). No model-specific size weighting or significance test was applied.

## What was measured

- **Topology:** TP4 uses GPUs 0–3 on one PCIe switch. TP8 uses 0–3 and 4–7 as PIX islands, with SYS between islands. Driver 570.124.06, nvcc 12.8.93, PyTorch 2.13.0+cu129. `NCCL_SOCKET_IFNAME="=lo"` selects loopback for bootstrap; no NCCL algorithm or P2P transport was forced.
- **Inputs:** independent FP32 `torch.randn` with generator seed `1234 + rank`, then cast to BF16. Size is the **per-rank AR input** or **per-rank complete AG output**. An AG input shard is size/TP. Hidden dimension is 4096 when divisible, otherwise one row with the exact shard width. Outliers and incomplete tiles can use raw transport; other distributions and placements may yield different winners.
- **Control:** the merged workspace at `e46b9d5` with its existing local integration, frozen before these changes (RoofDAG `iter-001`). Both versions were tuned separately on the same hardware. Each warm run reloaded its own cache and matched its cold `(variant, blocks, threads)` choices. The new measurements are from `iter-012`, not a minimum over candidates. No first-use compilation or tuning cost is included.
- **Graph:** eight distinct inputs per replay, restored before each replay so the in-place NCCL sum does not compound. CUDA events measure elapsed time divided by eight. **Eager:** host submission through completion on the current stream, one call per sample. Outputs were preallocated. AR used `cudagraph_max_batch=512` for graph and `0` for eager. AG used matching `tune_mode="graph"` or `"eager"`.
- **Aggregation:** after warmup, discard seven samples and take the median of 31 per rank. Use the maximum rank median, then take the median of three process runs per implementation and shape. Rounds one and three ran stock before new, NCCL before PCIe. Round two reversed both. The NCCL column is the run paired with the new version. All 120 graph comparisons passed 1.30× individually. Failed bootstrap attempts were logged and restarted, not counted as timing samples.
- **Checks:** validate SUM against an FP32 reference using the library's error bound and verify rank-ordered AG against NCCL. Separate bitwise stress tests replayed 500 changing inputs on each TP degree (1,500 AR and 1,500 AG calls per rank), including raw escape, signed zero, tails and uneven launch grids. SUM is not required to match the rounding of a different reduction tree.

## Optimization record

RoofDAG `4ae03d7` recorded 13 nodes including the NCCL baseline and stock. The retained path was `000 → 001 → 003 → 004 → 006 → 012`. TP8 direct/paired AG, cyclic 512-byte AR stripes, and a three-plane BF16 transport were measured separately. The first overlapped wave schedule (`011`) failed a TP8 correctness check at 4 blocks × 1024 threads. The retained schedule advances by whole grid strides to preserve matching CTA ownership. [Protocol details](../architecture.md) · [Tuning and cache invalidation](../tuning.md)

The search used a fixed initial NCCL reference. Its headline ratio is **not** the paired remeasurement in this report. A separate reverse-order rerun after the final alignment, counter reporting and layout checks reproduced all 56 tactics, 40/40 graph passes (minimum 1.320×), and 16/16 eager wins. It is not pooled into the three rounds.

## Per-size latencies

All times are µs per call. `Stock` is the earlier tuned library; `New` is the tuned result. `Config` gives blocks × threads for SM kernels or pieces × grid for CE codecs. Ratios below 1 in the last comparison mean a regression against stock.

### TP4 AllReduce

| Mode | Size | NCCL | Stock | New | NCCL/New | Stock/New | Variant | Config |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| Graph | 8 KiB | 9.984 | 3.840 | 4.096 | 2.437× | 0.937× | `STAGED` | 64 × 64 |
| Graph | 16 KiB | 10.880 | 4.352 | 4.476 | 2.431× | 0.972× | `STAGED` | 8 × 128 |
| Graph | 32 KiB | 12.032 | 5.120 | 5.120 | 2.350× | 1.000× | `STAGED` | 64 × 128 |
| Graph | 64 KiB | 16.512 | 6.656 | 6.656 | 2.481× | 1.000× | `STAGED` | 64 × 128 |
| Graph | 128 KiB | 25.600 | 10.880 | 10.752 | 2.381× | 1.012× | `STAGED` | 32 × 512 |
| Graph | 256 KiB | 42.752 | 19.328 | 18.432 | 2.319× | 1.049× | `STAGED` | 32 × 1024 |
| Graph | 512 KiB | 73.216 | 37.120 | 34.304 | 2.134× | 1.082× | `LOSSLESS_PUSH` | 8 × 512 |
| Graph | 1 MiB | 100.992 | 82.048 | 61.568 | 1.640× | 1.333× | `LOSSLESS_PUSH` | 16 × 512 |
| Graph | 2 MiB | 169.984 | 156.672 | 116.096 | 1.464× | 1.350× | `LOSSLESS_PUSH` | 64 × 256 |
| Graph | 4 MiB | 294.656 | 286.848 | 223.744 | 1.317× | 1.282× | `LOSSLESS_PUSH` | 64 × 256 |
| Eager | 8 MiB | 592.770 | 511.706 | 464.183 | 1.277× | 1.102× | `LOSSLESS_PUSH` | 96 × 256 |
| Eager | 16 MiB | 1161.872 | 877.269 | 870.974 | 1.334× | 1.007× | `LOSSLESS_CODEC` | 2 × 256 |
| Eager | 32 MiB | 2301.111 | 1769.495 | 1772.448 | 1.298× | 0.998× | `LOSSLESS_CODEC` | 2 × 256 |
| Eager | 64 MiB | 4554.212 | 3507.389 | 3490.279 | 1.305× | 1.005× | `LOSSLESS_CODEC` | 2 × 256 |

### TP4 AllGather

| Mode | Size | NCCL | Stock | New | NCCL/New | Stock/New | Variant | Config |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| Graph | 8 KiB | 8.832 | 6.016 | 6.016 | 1.468× | 1.000× | `FLAT_PUSH` | 1 × 512 |
| Graph | 16 KiB | 9.600 | 6.144 | 6.144 | 1.563× | 1.000× | `FLAT_PUSH` | 1 × 512 |
| Graph | 32 KiB | 10.496 | 6.656 | 6.784 | 1.547× | 0.981× | `FLAT_PUSH` | 1 × 512 |
| Graph | 64 KiB | 12.288 | 8.064 | 7.936 | 1.548× | 1.016× | `LOSSLESS_PUSH` | 4 × 256 |
| Graph | 128 KiB | 16.640 | 10.368 | 9.728 | 1.711× | 1.066× | `LOSSLESS_PUSH` | 8 × 512 |
| Graph | 256 KiB | 25.344 | 13.952 | 12.672 | 2.000× | 1.101× | `LOSSLESS_PUSH` | 8 × 512 |
| Graph | 512 KiB | 46.464 | 22.272 | 19.712 | 2.357× | 1.130× | `LOSSLESS_PUSH` | 32 × 128 |
| Graph | 1 MiB | 62.592 | 39.040 | 33.024 | 1.895× | 1.182× | `LOSSLESS_PUSH` | 16 × 256 |
| Graph | 2 MiB | 97.024 | 73.600 | 60.800 | 1.596× | 1.211× | `LOSSLESS_PUSH` | 32 × 512 |
| Graph | 4 MiB | 159.616 | 144.512 | 115.456 | 1.382× | 1.252× | `LOSSLESS_PUSH` | 32 × 512 |
| Eager | 8 MiB | 317.706 | 278.469 | 245.358 | 1.295× | 1.135× | `LOSSLESS_PUSH` | 64 × 512 |
| Eager | 16 MiB | 607.883 | 476.310 | 464.856 | 1.308× | 1.025× | `LOSSLESS_PUSH` | 64 × 512 |
| Eager | 32 MiB | 1182.642 | 876.754 | 878.262 | 1.347× | 0.998× | `LOSSLESS_RECURSIVE_DOUBLING` | 2 × 256 |
| Eager | 64 MiB | 2330.158 | 1730.570 | 1725.346 | 1.351× | 1.003× | `LOSSLESS_RECURSIVE_DOUBLING` | 4 × 256 |

### TP8 AllReduce

| Mode | Size | NCCL | Stock | New | NCCL/New | Stock/New | Variant | Config |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| Graph | 8 KiB | 39.680 | 5.248 | 5.376 | 7.381× | 0.976× | `UNSTAGED` | 12 × 64 |
| Graph | 16 KiB | 41.856 | 5.632 | 5.632 | 7.432× | 1.000× | `UNSTAGED` | 16 × 64 |
| Graph | 32 KiB | 43.776 | 6.400 | 6.528 | 6.706× | 0.980× | `UNSTAGED` | 32 × 128 |
| Graph | 64 KiB | 49.152 | 8.192 | 8.320 | 5.908× | 0.985× | `UNSTAGED` | 32 × 128 |
| Graph | 128 KiB | 108.416 | 12.544 | 12.672 | 8.556× | 0.990× | `UNSTAGED` | 32 × 512 |
| Graph | 256 KiB | 134.912 | 23.424 | 22.016 | 6.128× | 1.064× | `UNSTAGED` | 128 × 512 |
| Graph | 512 KiB | 196.736 | 49.152 | 43.776 | 4.494× | 1.123× | `UNSTAGED` | 16 × 256 |
| Graph | 1 MiB | 363.776 | 118.528 | 84.096 | 4.326× | 1.409× | `UNSTAGED` | 16 × 256 |
| Graph | 2 MiB | 308.352 | 241.536 | 159.488 | 1.933× | 1.514× | `LOSSLESS_PUSH` | 8 × 512 |
| Graph | 4 MiB | 421.760 | 422.912 | 317.440 | 1.329× | 1.332× | `LOSSLESS_PUSH` | 8 × 512 |
| Eager | 8 MiB | 736.017 | 734.723 | 682.425 | 1.079× | 1.077× | `LOSSLESS_PUSH` | 32 × 256 |
| Eager | 16 MiB | 1381.099 | 1343.400 | 1230.899 | 1.122× | 1.091× | `LOSSLESS_PUSH` | 128 × 1024 |
| Eager | 32 MiB | 2663.204 | 2660.432 | 2286.877 | 1.165× | 1.163× | `LOSSLESS_PUSH` | 96 × 1024 |
| Eager | 64 MiB | 5279.046 | 4957.652 | 4475.744 | 1.179× | 1.108× | `LOSSLESS_PUSH` | 96 × 1024 |

### TP8 AllGather

| Mode | Size | NCCL | Stock | New | NCCL/New | Stock/New | Variant | Config |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| Graph | 8 KiB | 26.752 | 15.104 | 8.576 | 3.119× | 1.761× | `FLAT_PUSH` | 1 × 256 |
| Graph | 16 KiB | 27.520 | 15.488 | 9.088 | 3.028× | 1.704× | `FLAT_PUSH` | 1 × 256 |
| Graph | 32 KiB | 28.672 | 16.000 | 10.240 | 2.800× | 1.563× | `FLAT_PUSH` | 1 × 256 |
| Graph | 64 KiB | 32.128 | 17.280 | 12.672 | 2.535× | 1.364× | `FLAT_PUSH` | 1 × 512 |
| Graph | 128 KiB | 62.720 | 20.864 | 17.660 | 3.552× | 1.181× | `LOSSLESS_PUSH` | 2 × 512 |
| Graph | 256 KiB | 75.904 | 28.160 | 22.912 | 3.313× | 1.229× | `LOSSLESS_PUSH` | 2 × 512 |
| Graph | 512 KiB | 105.344 | 41.728 | 29.184 | 3.610× | 1.430× | `LOSSLESS_PUSH` | 8 × 512 |
| Graph | 1 MiB | 191.488 | 70.136 | 47.360 | 4.043× | 1.481× | `LOSSLESS_PUSH` | 8 × 512 |
| Graph | 2 MiB | 173.568 | 126.720 | 81.024 | 2.142× | 1.564× | `LOSSLESS_PUSH` | 8 × 512 |
| Graph | 4 MiB | 227.584 | 245.760 | 149.888 | 1.518× | 1.640× | `LOSSLESS_PUSH` | 8 × 512 |
| Eager | 8 MiB | 388.923 | 403.661 | 311.357 | 1.249× | 1.296× | `LOSSLESS_PUSH` | 8 × 512 |
| Eager | 16 MiB | 718.448 | 669.750 | 597.902 | 1.202× | 1.120× | `LOSSLESS_PUSH` | 32 × 512 |
| Eager | 32 MiB | 1361.489 | 1144.286 | 1136.510 | 1.198× | 1.007× | `LOSSLESS_PUSH` | 32 × 512 |
| Eager | 64 MiB | 2687.007 | 2125.475 | 2128.156 | 1.263× | 0.999× | `LOSSLESS_ROTATING_RING` | 2 × 256 |

## Separate TP8 eager selection check

This check uses **64 MiB of input per rank**, i.e. 64 MiB AR or **512 MiB AG output**. It is not a point added to the sweep. The historical AR assertion requires `LOSSLESS_ISLAND_3BIT` (12). It failed on both tune and reload because the measured envelope and public dispatcher agreed on `LOSSLESS_PUSH` (13). Output and latency checks passed. The default remains strict. With `--expect-variant LOSSLESS_PUSH` a fresh tune and reload both passed; this option does not force the selection. AG selected the original `LOSSLESS_ROTATING_RING_3BIT` (8) on tune and reload.

| Op | Pass | Selected | NCCL µs | Tuned µs | Ratio |
| --- | --- | --- | ---: | ---: | ---: |
| AllReduce | Tune | `LOSSLESS_PUSH` | 5267.121 | 4430.889 | 1.189× |
| AllReduce | Reload | `LOSSLESS_PUSH` | 5264.076 | 4457.196 | 1.181× |
| AllGather | Tune | `LOSSLESS_ROTATING_RING_3BIT` | 21213.386 | 15062.311 | 1.408× |
| AllGather | Reload | `LOSSLESS_ROTATING_RING_3BIT` | 21263.625 | 15100.483 | 1.408× |

Run the single-size AR check on an idle, ordered TP8 node using a fresh cache path:

```bash
for action in --tune reload; do
  options=()
  if [[ "$action" == --tune ]]; then options+=(--tune); fi
  torchrun --standalone --nproc-per-node=8 benchmarks/check_tp8_eager_selection.py \
    --op ar --per-rank-mib 64 --expect-variant LOSSLESS_PUSH \
    --cache ar-64.json --output "ar-${action#--}.json" "${options[@]}" || exit 1
done
```

For a general sweep use the [benchmark CLI](../../benchmarks/README.md). Match sizes, modes and capacity, rerun `tune()` after upgrading and call `prepare()` before capture. A default CLI run does not reproduce the paired three-process protocol automatically.
