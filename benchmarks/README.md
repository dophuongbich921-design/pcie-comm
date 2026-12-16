# pcie-comm Benchmark Suite

`benchmarks/bench_collectives.py` provides a one-click benchmark comparing **`pcie-comm`** against **NCCL** across `AllReduce` (`ar`), `AllGather` (`ag`), `ReduceScatter` (`rs`), and `LosslessAllReduce` (`lossless_ar`).

It reports:
- **Latency (`µs`)** — cross-rank max median latency (default eager, one host call through stream completion; use `--mode graph` for historical replay comparisons)
- **Algorithm Bandwidth (`algbw`, GB/s)** — `payload_bytes / latency`
- **Bus Bandwidth (`busbw`, GB/s)** — standard NCCL formula (`2*(N-1)/N * algbw` for AR; `(N-1)/N * algbw` for AG/RS)
- **Speedup** — `NCCL / pcie-comm`
- Optional **Markdown tables**, **JSON**, and **zero-dependency SVG plots**

## Quick Examples

### 1. TP4 Full Collective Sweep (8 KiB – 64 MiB, with 1D Envelope Autotune & Verification)

```bash
torchrun --standalone --nproc_per_node=4 benchmarks/bench_collectives.py \
  --ops ar,ag,rs --dtype bf16 \
  --min-bytes 8K --max-bytes 64M \
  --tune --tune-cache-dir ./bench-cache --verify \
  --output-md tp4_report.md --output-svg tp4_latency.svg
```

### 2. Large-Tensor Lossless AllReduce vs NCCL (256 MiB – 1 GiB)

```bash
# TP4 (intra-island CE Butterfly + Lossless Codec)
torchrun --standalone --nproc_per_node=4 benchmarks/bench_collectives.py \
  --ops lossless_ar --dtype bf16 \
  --sizes 256M,512M,768M,1G --verify

# TP8 (CUDA IPC + CE with the BF16 codec)
torchrun --standalone --nproc_per_node=8 benchmarks/bench_collectives.py \
  --ops lossless_ar --dtype bf16 \
  --sizes 256M,512M,768M,1G --verify
```

To compare compressed AllGather against NCCL on TP2, TP4 or TP8, pass `--ops lossless_ag --verify`. Sizes count gathered output bytes. For example, `--sizes 8388608,8388672` compares 2 MiB per rank with the same local input plus one 16-byte pack.

Use `--ops ag --dtype bf16 --tune --verify` to benchmark the ordinary AllGather dispatcher across raw transport, compressed ring (v3), compressed recursive doubling (v4), and the topology-specific variants on ordered TP8. Add `--no-enable-codec` for a raw-only run. On TP8 an 8 MiB gathered output corresponds to a 1 MiB input per rank.

### 3. Reuse Persisted Autotune Cache (Zero Tuning Overhead)

```bash
torchrun --standalone --nproc_per_node=4 benchmarks/bench_collectives.py \
  --ops ar,ag,rs --dtype bf16 \
  --tune-cache-dir ./bench-cache
```

For compressed TP8 AllReduce and AllGather on two four-GPU islands, see the [topology-specific benchmark, diagrams and results](../docs/benchmarks/tp8_islands.md).

The [rotating-ring experiment](../docs/benchmarks/tp8_rotating_ring/README.md) includes the one-peer copy benchmark, per-size AG results, and the public tuner/cache replay.

Use `--mode eager --tune --verify` for large-message qualification. Each eager sample starts at CPU submission and ends after the current CUDA stream completes. Use `--pcie-first` to reverse the order of NCCL and pcie-comm. The AR reference starts each eager sample with the same rank-local input. A TP8 AG CLI size of `2G` corresponds to 256 MiB per rank. [Commands, cache selections and results](../docs/benchmarks/tp8_large_eager/README.md)

`check_tp8_eager_selection.py` tests one exact winner at **64 MiB or more of input per rank**. The default is still the 3-bit island (AR) or rotating ring (AG). Pass `--expect-variant LOSSLESS_PUSH` on both the tuning and reload commands to check SM push instead. This changes only the assertion, not the tuner, dispatch, correctness check or NCCL threshold. The output reports `blocks`/`threads` for SM push and `pieces`/`grid` for CE codecs. See the [TP4/TP8 inference comparison](../docs/benchmarks/inference_push.md) for a separate sweep using full AG output sizes.
