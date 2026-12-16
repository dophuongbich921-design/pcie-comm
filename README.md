<div align="center">

# pcie-comm

**High-Performance PCIe IPC Collectives with 1D Envelope Autotuning, CE Pipelining & Bit-Exact Lossless Compression**

[![License](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg?logo=python&logoColor=white)](pyproject.toml)
[![CUDA](https://img.shields.io/badge/CUDA-12.x-76B900.svg?logo=nvidia&logoColor=white)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5%2B-EE4C2C.svg?logo=pytorch&logoColor=white)](pyproject.toml)
[![Language](https://img.shields.io/badge/Docs-English%20%7C%20%E4%B8%AD%E6%96%87-10b981.svg)](README_zh.md)

[English](README.md) | [简体中文](README_zh.md)

</div>

---

`pcie-comm` is a standalone, CUDA-Graph-native collective communication library (`AllReduce`, `AllGather`, `ReduceScatter`) engineered for single-node **PCIe multi-GPU** servers (2 / 4 / 8 GPUs). It optimizes communication across PCIe switches and NUMA sockets without requiring NVLink, root privileges, or driver modifications.

### Core Features

- **Multi-Tier Collective Operator Matrix**: Automatically spans tiny-payload SM kernels (`UNSTAGED` / `STAGED`), medium-payload `STAGED_RING`, Copy Engine rings, TP4 two-stream CE Butterfly, and compressed ring and recursive-doubling AllGather.
- **On-the-Fly Bit-Exact Lossless Codec**: Compresses BF16 exponent windows with a shared outlier pool inside CUDA Graph replay. Earlier codec benchmarks reduced 256 MiB – 1 GiB BF16 randn AllReduce latency by **27.8%–31.2% vs tuned NCCL 2.29.7** on two and four L40S GPUs with zero quantization and automatic raw fallback.
- **1D Payload-Bytes Envelope Autotuner**: Discovers exact hardware algorithm crossovers via sparse anchor scans and secant bisection, compiling an Alignment-Pareto piecewise $\alpha\text{-}\beta$ lower envelope (**up to 5.25× faster on TP4 / 8.21× on TP8** than static heuristics).
- **Three-Tier Zero-Recompile Caching**: Combines in-process FFI handle reuse, **DeepJIT** atomic C++ disk caching (`builds == 0` on warm restarts), and persisted 1D envelope configs.
- **Drop-In & Self-Contained**: Pure `pip install` with bundled CUDA kernels and TVM-FFI bindings — no external collective framework dependency required.

---

## Performance

[TP4/TP8 inference benchmark](docs/benchmarks/inference_push.md) compares the tuned workspace with default NCCL and the earlier tuned dispatcher. It reports CUDA Graph replay and single-call eager latency separately. AllGather sizes in that report refer to the full output, not one input shard.

NVIDIA L40S · PCIe Gen4 x16 · BF16 · CUDA Graph replay. [Benchmark methodology](docs/benchmarks/README.md)

![TP4 AllReduce latency by algorithm, with the measured lower envelope and NCCL](docs/benchmarks/ar_crossover_tp4.svg)

![Small-message AllReduce latency on two, four and eight GPUs](docs/benchmarks/small_msg_vs_nccl.svg)

![Large-tensor lossless AllReduce versus tuned NCCL on BF16 randn inputs](docs/benchmarks/lossless_vs_nccl.svg)

![Small-message AllGather latency on two, four and eight GPUs](docs/benchmarks/ag_small_vs_nccl.svg)

![Large-tensor BF16 randn AllGather latency versus tuned NCCL](docs/benchmarks/ag_large_vs_nccl.svg)

---

## System Architecture

![pcie-comm System Architecture](docs/architecture.svg)

---

## Quickstart (30 Seconds)

### Requirements

- Linux with 2, 4, or 8 PCIe-connected NVIDIA GPUs supporting CUDA IPC / P2P
- Python 3.10+, PyTorch 2.5+ (CUDA build), `apache-tvm-ffi>=0.1.11,<0.2`, CUDA Toolkit 12.x (`nvcc`), C++20 compiler with `<format>` (e.g., GCC 13+)

### Installation

```bash
git clone --recursive https://github.com/dophuongbich921-design/pcie-comm.git
cd pcie-comm
pip install -e ".[test]"
```

> If you already cloned without `--recursive`, run `git submodule update --init --recursive` first.
> In Conda environments with a newer GCC than the host OS, prepend `export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"` so PyTorch loads the matching `libstdc++`.

### 1. Minimal Collective Example (AR / AG / RS with 1D Envelope Autotuning)

Run with `torchrun --standalone --nproc_per_node=4 example.py`:

```python
import os
import torch
import torch.distributed as dist
from pcie_comm import (
    PcieIpcAllReduceWorkspace,
    PcieIpcAllGatherWorkspace,
    PcieIpcReduceScatterWorkspace,
)

torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
dist.init_process_group("nccl")
world = dist.get_world_size()

# --- AllReduce ---
with PcieIpcAllReduceWorkspace(
    group=dist.group.WORLD,
    max_numel=16 * 4096,
    dtype=torch.bfloat16,
    tune_cache="./ar-envelope.json",
) as ws:
    ws.tune()  # Run once per machine; omit in production to load from tune_cache
    x = torch.randn(8, 4096, device="cuda", dtype=torch.bfloat16)
    y = ws.all_reduce(x)

# --- AllGather & ReduceScatter ---
with PcieIpcAllGatherWorkspace(dist.group.WORLD, max_numel=8 * 4096, dtype=torch.bfloat16) as ag:
    ag.tune()  # Run once to compare raw transport, compressed ring and compressed recursive doubling
    gathered = ag.all_gather(x)  # [world * 8, 4096]

with PcieIpcReduceScatterWorkspace(dist.group.WORLD, max_numel=8 * 4096, dtype=torch.bfloat16) as rs:
    shard = rs.reduce_scatter(gathered)  # [8, 4096]

dist.destroy_process_group()
```

By default, AllReduce tuning measures eager launches for payloads of at least 64 MiB per rank or batches above 512. Smaller requests use CUDA Graph replay measurements. Set the serving threshold with `ws.tune([4096], cudagraph_max_batch=256)`, or use zero for eager-only measurements. All ranks must pass the same threshold.

On TP2, TP4 and TP8, BF16 `ag.all_gather(x)` uses the measured winner for the local shard size, or a raw seed without a matching tuning cache. The compressed CE schedules share one extra allocation per rank of `world_size × max_numel × 2` bytes plus 32 KiB. FP16 and FP32 use raw transport. To use compressed recursive doubling directly with its smaller TP4/TP8 workspace, use `LosslessAllGatherWorkspace(group, max_numel)`.

**Retune after upgrading.** On TP4 and ordered TP8 (4+4), BF16 AllReduce and AllGather can select `LOSSLESS_PUSH` with the usual `blocks` and `threads` grid settings. It preserves transport bits, not the rounding order of other SUM algorithms. AllGather also supports raw `FLAT_PUSH` on TP8 and `ISLAND_PUSH` on ordered TP8. `enable_codec=False` excludes compressed transports. Use `tune_mode="graph"` or `"eager"` on the AllGather constructor to match serving. Call `prepare()` before capture and reuse aligned, non-overlapping `out=` buffers. [Tuning guide](docs/tuning.md)

### 2. Large-Tensor Lossless AllReduce (CUDA Graph)

```python
import torch
import torch.distributed as dist
from pcie_comm import LosslessAllReduceWorkspace

x = torch.randn(1, 128 * 1024 * 1024, device="cuda", dtype=torch.bfloat16)  # 256 MiB
y = torch.empty_like(x)

ws = LosslessAllReduceWorkspace(dist.group.WORLD, x.numel())
ws.all_reduce(x, y)  # Warmup & check before CUDA Graph capture
torch.cuda.synchronize()
dist.barrier()

graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph):
    ws.all_reduce(x, y)
graph.replay()
torch.cuda.synchronize()

graph.reset()
dist.barrier()
ws.destroy()
```

### 3. vLLM Integration (Preset Tiers & Graph/Eager Split)

Use `pcie_comm.integrations.vllm.VllmPcieIpcAllReduce` to keep **workspace capacity** (`PCIE_COMM_VLLM_MAX_TOKENS`, e.g. `8196` with preset tiers `(128, 256, 512, 1024, 2048, 4096, 8192, 16384)` plus the exact value) decoupled from the **CUDA Graph / Eager boundary** (`PCIE_COMM_VLLM_CUDAGRAPH_MAX_BATCH`, defaulting to `max(capture_sizes)`, e.g. `512`). See [docs/vllm_integration.md](docs/vllm_integration.md) for full wiring, fallback rules, and 4× L40S serving benchmarks.

### 4. One-Click Benchmark vs NCCL

```bash
torchrun --standalone --nproc_per_node=4 benchmarks/bench_collectives.py \
  --ops ar,ag,rs --dtype bf16 --min-bytes 8K --max-bytes 64M \
  --tune --verify --output-md report.md --output-svg latency.svg
```

---

## Documentation

| Guide | Description |
| --- | --- |
| [docs/architecture.md](docs/architecture.md) | Operator matrix (`v0`–`v13`), TP4 CE Butterfly, TP8 AllGather, Lossless Codec wire format, DeepJIT cache internals, and upstream provenance |
| [docs/tuning.md](docs/tuning.md) | 1D Payload-Bytes Lower-Envelope autotuner, cache key schemas, TP8 rank placement, validation & code formatting |
| [docs/vllm_integration.md](docs/vllm_integration.md) | Standalone vLLM adapter (`VllmPcieIpcAllReduce`), preset token tiers, Graph/Eager boundary (`cudagraph_max_batch`), and 4× L40S serving measurements |
| [docs/benchmarks/README.md](docs/benchmarks/README.md) | Hardware, timing protocol, correctness checks and how to read the AllReduce and AllGather charts |
| [benchmarks/README.md](benchmarks/README.md) | Reproducible `bench_collectives.py` CLI reference and recipes |

## License & Acknowledgments

Licensed under [Apache-2.0](LICENSE) (see [NOTICE](NOTICE)). Initial PCIe IPC collective primitives were adapted from [FlashInfer](https://github.com/flashinfer-ai/flashinfer), and disk artifact persistence builds on [DeepJIT](third_party/DeepJIT) as an unmodified submodule.
