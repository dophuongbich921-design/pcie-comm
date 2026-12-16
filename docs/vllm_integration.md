# vLLM Integration Guide

`pcie-comm` provides a standalone vLLM AllReduce adapter in [`pcie_comm.integrations.vllm`](../pcie_comm/integrations/vllm.py) (`VllmPcieIpcAllReduce`). It requires no `flashinfer` runtime dependency and can be installed alongside vLLM builds that pin `apache-tvm-ffi==0.1.11` (`pcie-comm` declares `apache-tvm-ffi>=0.1.11,<0.2`).

---

## 1. Two Separate Token Limits: Workspace Capacity vs. Graph/Eager Boundary

When integrating `pcie-comm` into vLLM, keep **workspace capacity** and the **CUDA Graph / Eager boundary** strictly decoupled:

| Concept | Parameter / Env Var | Typical Value | Role |
| --- | --- | --- | --- |
| **Workspace max tokens** | `max_tokens` / `PCIE_COMM_VLLM_MAX_TOKENS` (alias `VLLM_PCIE_MAX_TOKENS`) | `8196` (matches `--max-num-batched-tokens`) | Sets IPC slab capacity (`max_numel = workspace_max_tokens * hidden_dim`) and prepared shapes. Any tensor with `numel > max_numel` falls back to PyNCCL (`all_reduce()` returns `None`). |
| **Preset token tiers** | `preset_tiers` (`DEFAULT_PRESET_TOKEN_TIERS`) | `(128, 256, 512, 1024, 2048, 4096, 8192, 16384)` | Intermediate batch sizes merged into `batches` up to `max_tokens`, **plus the exact `max_tokens` value itself** so non-power-of-two limits (e.g. `8196`) are never truncated to `8192`. |
| **CUDA Graph / Eager boundary** | `cudagraph_max_batch` / `PCIE_COMM_VLLM_CUDAGRAPH_MAX_BATCH` (alias `VLLM_PCIE_CUDAGRAPH_MAX_BATCH`) | `512` (defaults to `max(capture_sizes)`) | Controls the split between CUDA Graph replay envelopes (`batch <= cudagraph_max_batch`, e.g. decode) and Eager launch envelopes (`batch > cudagraph_max_batch`, e.g. long prefill). Set `0` for eager-only, or `"auto"` for `<= 512` tokens & `< 64 MiB`. |

### Why This Split Matters

- If `max_tokens` is left at the CUDA Graph capture limit (`512`), an 8196-token prefill chunk exceeds `max_numel` and silently falls back to PyNCCL (zero prefill speedup).
- If `max_tokens` is widened to `8196` while `cudagraph_max_batch` stays at `512`:
  - **Decode batches (`<= 512` tokens)** are tuned and dispatched via the **CUDA Graph replay** envelope (typically selecting `STAGED`).
  - **Prefill chunks (`> 512` tokens, up to `8196`)** are tuned and dispatched via the **Eager** envelope (accounting for host launch overhead, typically selecting `LOSSLESS_CODEC` on BF16).

---

## 2. Installation & Compiler Notes

```bash
# Inside your vLLM environment (e.g. vLLM 0.32.0+cu129 with apache-tvm-ffi==0.1.11)
git clone --recursive https://github.com/dophuongbich921-design/pcie-comm.git
cd pcie-comm

# DeepJIT requires a C++20 compiler with <format> (GCC 13+).
# If the host system ships GCC 11, point CC/CXX to a Conda or user-installed GCC 13+:
export CC=/path/to/gcc-13 CXX=/path/to/g++-13
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"

pip install --no-build-isolation -e .
```

---

## 3. Wiring `VllmPcieIpcAllReduce` into vLLM

```python
import torch
from pcie_comm.integrations.vllm import VllmPcieIpcAllReduce

comm = VllmPcieIpcAllReduce(
    group=tp_group,
    device=device,
    hidden_dim=hidden_size,
    dtype=torch.bfloat16,
    capture_sizes=cudagraph_capture_sizes,  # e.g. [1, 2, 4, ..., 512]
    max_tokens=8196,                        # or leave None to read PCIE_COMM_VLLM_MAX_TOKENS
    cudagraph_max_batch=None,               # defaults to max(capture_sizes) == 512
    tune_group=tp_cpu_group,
)

# Inside your communicator all_reduce():
def all_reduce(inp: torch.Tensor) -> torch.Tensor:
    out = comm.all_reduce(inp)
    if out is not None:
        return out
    return default_pynccl_all_reduce(inp)
```

### Typical `vllm serve` Environment Setup (TP4, 8196-Token Prefill + 512-Token Graph)

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3
export PCIE_COMM_CACHE_DIR="$HOME/.cache/pcie_comm"
export PCIE_COMM_VLLM_MAX_TOKENS=8196
export PCIE_COMM_VLLM_CUDAGRAPH_MAX_BATCH=512

vllm serve /path/to/Qwen3.5-27B \
  --tensor-parallel-size 4 \
  --max-num-batched-tokens 8196 \
  --compilation-config '{"max_cudagraph_capture_size":512}'
```

---

## 4. Eligibility, Fallback & Observability

`VllmPcieIpcAllReduce` handles a tensor when all of the following hold:
- `world_size` is in `{2, 4, 8}` and `dtype` is `torch.bfloat16` or `torch.float16` (otherwise `comm.disabled` is set to `True` at startup with `comm.disabled_reason` populated).
- `inp` is non-scalar (`ndim >= 1`), contiguous, 16-byte aligned with a 16-byte-divisible byte length, on `comm.device`, matches `dtype` and `hidden_dim`, and satisfies `0 < inp.numel() <= comm.config.max_numel`.

Any tensor outside these bounds returns `None` from `comm.all_reduce(inp)` so the caller falls back to PyNCCL cleanly. On startup, rank 0 logs the active implementation version, TP size, dtype, `workspace_max_tokens`, `max_numel`, `cudagraph_max_batch`, prepared `batches`, and `tune_cache` path. Runtime hit/fallback counters are available on `comm.hit_count` and `comm.fallback_count` without adding any synchronization or logging on the hot path.

---

## 5. Reference Serving Measurements (4× L40S PCIe, TP4)

Measured on 4× NVIDIA L40S (PCIe), vLLM `0.32.0+cu129`, `max_num_batched_tokens=8196`, `workspace_max_tokens=8196`, `cudagraph_max_batch=512`, 8196-token prompts (single-request prefill median over 12 requests; steady-state decode ITL P50 over 192 full-batch steps). Note that `Qwen3.5-27B-FP8` used Marlin FP8 weight compression with BF16 activations/AllReduce on L40S.

| Model (TP4) | Metric | PyNCCL Default | `pcie-comm` | Reduction |
| --- | --- | ---: | ---: | ---: |
| Qwen3.5-27B BF16 | Server Prefill (8196 tok) | 1328.21 ms | **1214.19 ms** | **-8.58%** |
| Qwen3.5-27B BF16 | Decode ITL P50 (Batch 16 / 32 / 48 / 64) | 30.16 / 37.15 / 46.71 / 53.31 ms | **27.91 / 33.50 / 41.58 / 48.63 ms** | **-7.46% to -10.98%** |
| Qwen3.5-27B-FP8 | Server Prefill (8196 tok) | 1359.77 ms | **1246.74 ms** | **-8.31%** |
| Qwen3.5-27B-FP8 | Decode ITL P50 (Batch 1 / 16 / 32 / 48 / 64) | 13.36 / 21.86 / 28.59 / 36.54 / 43.47 ms | **12.37 / 19.66 / 25.05 / 31.66 / 38.86 ms** | **-7.38% to -13.35%** |
