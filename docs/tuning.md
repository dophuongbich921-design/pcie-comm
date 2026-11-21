# Autotuning, Deployment & Validation Guide

## 1. 1D Payload-Bytes Envelope Autotuner

All three collective workspaces (`PcieIpcAllReduceWorkspace`, `PcieIpcAllGatherWorkspace`, `PcieIpcReduceScatterWorkspace`) share a unified **1D Payload-Bytes Lower-Envelope Autotuner** (`format_version: 2`).

Instead of exhaustively tuning every `(batch, hidden)` pair, `ws.tune()` models collective latency as a 1D function of payload byte size:

1. **Sparse High-Alignment Anchor Scan**: Evaluates valid candidates across `[base_divisor, max_numel * elem_size]` using floating-point normal samples (default BF16) with numerical correctness filtering against FP32 reference sums (exact equality for AG).
2. **Secant-Method Crossover Bisection**: Automatically zooms into transition points where one algorithm overtakes another (e.g., `UNSTAGED → STAGED → STAGED_RING → CE_RING → LOSSLESS_CODEC`).
3. **Alignment-Pareto Piecewise $\alpha\text{-}\beta$ Envelope**: Compiles measured points into a compact piecewise lower-envelope lookup table stratified by alignment divisibility and persists it to JSON.

### Usage Patterns

```python
# Recommended: zero-argument 1D envelope tuning (run once per machine)
ws.tune()

# Optional: restrict byte range
ws.tune(min_bytes=8 * 1024, max_bytes=64 * 1024 * 1024)

# Inspect winning algorithms & measured bandwidth across intervals
print(ws.tuning_envelope())

# Backward-compatible signature: fits 1D envelope once and projects {(batch, hidden): config}
configs = ws.tune(hiddens=[4096, 8192])
```

- **Production runs**: Do **not** call `ws.tune()` on every startup. Pass `tune_cache="./my-cache.json"` to load the persisted envelope with zero tuning overhead.
- **Explicit `prepare()` before CUDA Graph capture**: Call `ws.prepare([(rows, hidden), ...])` on all ranks before entering `torch.cuda.graph(...)`.
- **Warmup/Repeat floor**: AR tuning requires `warmup >= 10` and `repeat >= 50` to persist results.

---

## 2. Candidate Filtering, Correctness & Cache Keys

- **AllReduce**: Verifies numerical correctness (FP32 reference sum tolerance scaled by dtype and cross-rank $|x|$ sum), runs coarse screening (cross-rank max), keeps the top 48 candidates, and runs CUDA Graph fine timing (cross-rank mean) via `AutoTuner`.
- **AllGather / ReduceScatter**: Verifies correctness (exact bitwise match for AG; FP32 sum tolerance for RS) and selects winners via eager timing (cross-rank max).
- **Codec Participation**: `enable_codec=True` (default) includes `LOSSLESS_CODEC` in AR tuning. It searches pieces in `{1, 2, 4, 8, 16, 32, 64}` (capped at `64 / 16 / 4` for TP2 / TP4 / TP8) and reduction grids in `{32, 64, 128, 256}`. Set `enable_codec=False` to disable codec staging allocation (`4×` input on TP2, `6×` on TP4/TP8).
- **Cache Key Invalidation**:
  - AR keys include: byte bucket/envelope version, world size, hardware profile, workspace capacity, `max_blocks`, dtype, protocol version, memop capability, GPU logical placement, pipeline/codec flags, RDMA device/port/CPU signature, and sample policy ID.
  - AG/RS keys include: op/version, shape/envelope version, world size, rank placement fingerprint, `ordered_4plus4`, capacity, `max_blocks`, and dtype.
  - Modifying CUDA kernels or headers automatically invalidates the DeepJIT content hash on the next process launch (already-running processes must restart).

---

## 3. Configuring TP8 Cross-Island RDMA Ring

On 8-GPU dual-island PCIe servers (ranks 0–3 on Island 0, ranks 4–7 on Island 1), pass `RdmaRingConfig` with the InfiniBand HCA names ordered by logical GPU island:

```python
import torch.distributed as dist
from pcie_comm import PcieIpcAllReduceWorkspace, RdmaRingConfig

ws = PcieIpcAllReduceWorkspace(
    group=dist.group.WORLD,
    max_numel=max_tokens * hidden,
    rdma=RdmaRingConfig(
        devices=("mlx5_0", "mlx5_1"),  # Ordered to match Island 0 / Island 1
        proxy_cpus=(28, 60),           # Optional CPU core pinning
    ),
    tune_cache="./ar-tp8-rdma.json",
)
```

During initialization, `pcie-comm` collectively validates GPU island ordering, NIC NUMA affinity, active InfiniBand ports, and GPUDirect memory registration. Current RDMA transport uses InfiniBand LID/RC (single-node cross-island; RoCE and multi-node are not yet supported).

---

## 4. Stream & Lifecycle Constraints

- Each workspace is bound to a single ordered CUDA stream and does not support concurrent cross-stream calls.
- All ranks in the process group must invoke workspace methods (`tune`, `prepare`, collective ops, `destroy`) in identical order with matching shapes, dtypes, and configs.
- Before calling `ws.destroy()`, reset/delete all CUDA Graphs referencing the workspace and call `torch.cuda.synchronize()` + `dist.barrier()`.
- `LosslessAllReduceWorkspace.compression_stats(pieces=...)` is a synchronous diagnostic helper and must not be called inside CUDA Graph capture or timing regions.

---

## 5. Validation & Code Formatting

### CPU Unit & Packaging Tests

```bash
python -m pytest -q
python tools/check_standalone.py
python -m build --no-isolation
python tools/check_standalone.py --wheel dist/pcie_comm-*.whl
```

### Multi-GPU End-to-End Validation (Cold Build + Warm Zero-Compile Restart)

```bash
# 2, 4, or 8 GPUs
CUDA_VISIBLE_DEVICES=0,1 NPROC_PER_NODE=2 bash scripts/validate_pcie.sh

# TP4 / TP8 pipeline & stress validation
torchrun --standalone --nproc-per-node=4 tools/validate_ar_pipelines.py --mib 16 --tune --stress-replays 1000
torchrun --standalone --nproc-per-node=8 tools/validate_ar_pipelines.py --mib 16 --tune \
  --rdma-devices mlx5_0 mlx5_1 --proxy-cpus 28 60
```

### Code Formatting

```bash
black pcie_comm tests tools examples benchmarks setup.py
find pcie_comm/csrc pcie_comm/include csrc -type f \
  \( -name '*.cu' -o -name '*.cuh' -o -name '*.cpp' -o -name '*.h' -o -name '*.hpp' \) \
  -exec clang-format -i {} +
```
