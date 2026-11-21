# pcie-comm Benchmark Suite

`benchmarks/bench_collectives.py` provides a one-click benchmark comparing **`pcie-comm`** against **NCCL** across `AllReduce` (`ar`), `AllGather` (`ag`), `ReduceScatter` (`rs`), and `LosslessAllReduce` (`lossless_ar`).

It reports:
- **Latency (`µs`)** — cross-rank max median latency (CUDA Graph replay or eager mode)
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

# TP8 (intra-island CE + cross-island RDMA Ring + Lossless Codec)
torchrun --standalone --nproc_per_node=8 benchmarks/bench_collectives.py \
  --ops lossless_ar --dtype bf16 \
  --sizes 256M,512M,768M,1G \
  --rdma-devices mlx5_0 mlx5_1 --verify
```

### 3. Reuse Persisted Autotune Cache (Zero Tuning Overhead)

```bash
torchrun --standalone --nproc_per_node=4 benchmarks/bench_collectives.py \
  --ops ar,ag,rs --dtype bf16 \
  --tune-cache-dir ./bench-cache
```
