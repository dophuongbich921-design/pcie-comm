# Autotuning, Deployment & Validation Guide

## 1. 1D Payload-Bytes Envelope Autotuner

All three collective workspaces (`PcieIpcAllReduceWorkspace`, `PcieIpcAllGatherWorkspace`, `PcieIpcReduceScatterWorkspace`) share a unified **1D Payload-Bytes Lower-Envelope Autotuner** (`format_version: 3`).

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

AllGather defaults to `tune_mode="auto"`. At 64 MiB per input shard and above, candidate verification, screening and final timing all use direct launches. Below 64 MiB, finalists use CUDA Graph replay. A range crossing the boundary fits two independent envelopes. For deployments that always launch directly, construct `PcieIpcAllGatherWorkspace(..., tune_mode="eager")` on every rank. Pass the same option on restart to select the eager fit at all sizes. Explicit `"graph"` selects graph profiling throughout. ReduceScatter accepts these modes and retains its graph default. For both collectives, eager and graph measurements coexist in the same cache file. A graph-only entry with a matching candidate-set signature still serves graph lookups. Rerun tuning after a candidate-set version change. To inspect the envelope used for a size, call `ws.tuning_envelope(payload_bytes=...)`.

AllReduce defaults to `cudagraph_max_batch="auto"`. It times direct launches for payloads of 64 MiB per rank or more, and for batches over 512. A smaller payload with a batch of at most 512 uses graph timing. An explicit integer selects the historical batch-only policy at all payload sizes. For example, `ws.tune([4096], cudagraph_max_batch=256)` captures up to 256 tokens, while `cudagraph_max_batch=0` makes every measurement eager. The runtime computes batch as the product of the dimensions preceding the hidden dimension. The cache persists the batch limit and byte boundary with the corresponding envelopes. Existing caches keep their recorded policy; retune to apply the new default. Use `ws.tuning_envelope(batch=..., payload_bytes=...)` for a particular shape. For vLLM deployments that widen the IPC workspace above the CUDA Graph capture limit (e.g., `max_tokens=8196` with `cudagraph_max_batch=512`), see [vllm_integration.md](vllm_integration.md) and `pcie_comm.integrations.vllm`.

CUDA eager timing measures host wall time from each single call through stream completion. Warmup and synchronization of the rank barrier finish before the timed samples. The tuner ranks finalists by the maximum rank-local median, using the upper median for even sample counts, matching the eager benchmark.

- **Production runs**: Do **not** call `ws.tune()` on every startup. Pass `tune_cache="./my-cache.json"` to load the persisted envelope with zero tuning overhead.
- **Explicit `prepare()` before CUDA Graph capture**: Call `ws.prepare([(rows, hidden), ...])` on all ranks before entering `torch.cuda.graph(...)`.
- **Warmup/Repeat floor**: AR tuning requires `warmup >= 10` and `repeat >= 50` to persist results.

---

## 2. Candidate Filtering, Correctness & Cache Keys

- **Inference push**: BF16 `LOSSLESS_PUSH` uses an ordinary SM grid, not CE pieces. AllReduce (ID 13) requires at least 256 KiB per rank; AllGather (ID 10) uses local shard bytes. Both require TP4 or verified ordered TP8, a codec-enabled workspace and 16-byte aligned buffers. The tuner also compares raw TP8 `FLAT_PUSH` and, on ordered TP8, `ISLAND_PUSH` (ID 9). The new SM paths do not update CE piece counters. A missing piece count is not a zero compression ratio.
- **Upgrade**: retune both modes after upgrading. AllGather signature 16 and AllReduce `bf16-push-v10` invalidate previous BF16 choices. The raw TP4/TP8 AllReduce grid signatures also changed. The persisted envelope format remains v3. A cache miss uses a seed; constructing the workspace alone does not measure the new candidates.
- **AllReduce**: Verifies numerical correctness (FP32 reference sum tolerance scaled by dtype and cross-rank $|x|$ sum), screens launchable candidates and times survivors in the applicable eager or graph mode, using the maximum across ranks.
- **AllGather / ReduceScatter**: The tuner screens candidates in eager mode, then measures survivors in the configured timing mode using the slowest rank's latency. AllGather checks the output bytes in rank order. On BF16 it compares raw transport, compressed CE ring and compressed recursive doubling on the same input. Pass `enable_codec=False` to exclude the compressed schedules and their staging allocation. The AllGather cache key includes codec availability.
- **Codec Participation**: AR tuning includes `LOSSLESS_CODEC` by default for BF16. FP16 uses uncompressed candidates. It searches pieces in `{1, 2, 4, 8, 16, 32, 64}` (capped at `64 / 16 / 4` for TP2 / TP4 / TP8) and reduction grids in `{32, 64, 128, 256}`. CE and codec pieces accept 16-byte payload multiples. Only complete 256-element blocks are encoded, and the final partial block travels raw. Set `enable_codec=False` to disable codec staging allocation (2×, 5× and 4× input capacity for TP2, TP4 and TP8, respectively, plus metadata).
- **Cache Key Invalidation**:
  - AR keys include: byte bucket/envelope version, world size, hardware profile, workspace capacity, `max_blocks`, dtype, protocol version, memop capability, GPU logical placement, pipeline/codec flags, and sample policy ID.
  - AG/RS keys include: op/version, shape/envelope version, world size, rank placement fingerprint, `ordered_4plus4`, capacity, `max_blocks`, and dtype.
  - Modifying CUDA kernels or headers automatically invalidates the DeepJIT content hash on the next process launch (already-running processes must restart).

---

## 3. TP8 rank placement

On verified 4+4 placement, BF16 AllReduce also tunes `LOSSLESS_ISLAND` and `LOSSLESS_ISLAND_STAGGERED`. BF16 AllGather also tunes `LOSSLESS_RELAY_ONE`, `LOSSLESS_RELAY_TWO` and `LOSSLESS_ROTATING_RING` (ID 7). The rotating ring uses the existing eight-bank codec slab. AG exposes `LOSSLESS_ROTATING_RING_3BIT` (ID 8). AR exposes `LOSSLESS_ISLAND_3BIT` (ID 12). Both are independent candidates starting at 64 MiB per-rank BF16 input on ordered TP8. They use the existing island/ring slab and can fall back losslessly on each piece. Retune after upgrading to measure and persist the winning variant. The topology gate applies to explicit configs and persisted tactics. For the per-rank traffic, dedicated workspace footprints and comparisons with the ring, see [TP8 island collectives](benchmarks/tp8_islands.md).

Use a single-host group with peer-accessible GPUs. Assign ranks 0–3 to one island and 4–7 to the other so that only the first compressed AllGather exchange (XOR 4) crosses islands. Construct `LosslessAllGatherWorkspace(group, max_numel)` with the largest rank-local input element count.

---

## 4. Stream & Lifecycle Constraints

- Each workspace is bound to a single ordered CUDA stream and does not support concurrent cross-stream calls.
- All ranks in the process group must invoke workspace methods (`tune`, `prepare`, collective ops, `destroy`) in identical order with matching shapes, dtypes, and configs.
- Before calling `ws.destroy()`, reset/delete all CUDA Graphs referencing the workspace and call `torch.cuda.synchronize()` + `dist.barrier()`.
- After a collective completes, `ws.compression_mode_counts(pieces=...)` returns the rank-local counts of raw, compact and pooled encodes from the last call. `ws.compression_stats()` combines the two compressed modes. Pass the piece count used by the call and collect both diagnostics outside timing and graph capture.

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

# Bitwise rank-order and raw-tail checks in eager mode and CUDA Graph replay
torchrun --standalone --nproc-per-node=4 tools/validate_lossless_ar.py --op ag --numel 524296

# TP4 / TP8 pipeline & stress validation
torchrun --standalone --nproc-per-node=4 tools/validate_ar_pipelines.py --mib 16 --tune --stress-replays 1000
torchrun --standalone --nproc-per-node=8 tools/validate_lossless_ar.py --op ag
```

### Code Formatting

```bash
black pcie_comm tests tools examples benchmarks setup.py
find pcie_comm/csrc pcie_comm/include csrc -type f \
  \( -name '*.cu' -o -name '*.cuh' -o -name '*.cpp' -o -name '*.h' -o -name '*.hpp' \) \
  -exec clang-format -i {} +
```
