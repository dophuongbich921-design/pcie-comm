<div align="center">

# pcie-comm

**High-Performance PCIe IPC Collectives with 1D Envelope Autotuning, CE/RDMA Pipelining & Bit-Exact Lossless Compression**

[![License](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg?logo=python&logoColor=white)](pyproject.toml)
[![CUDA](https://img.shields.io/badge/CUDA-12.x-76B900.svg?logo=nvidia&logoColor=white)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5%2B-EE4C2C.svg?logo=pytorch&logoColor=white)](pyproject.toml)
[![Language](https://img.shields.io/badge/Docs-English%20%7C%20%E4%B8%AD%E6%96%87-10b981.svg)](README_zh.md)

[English](README.md) | [简体中文](README_zh.md)

</div>

---

`pcie-comm` is a standalone, CUDA-Graph-native collective communication library (`AllReduce`, `AllGather`, `ReduceScatter`) engineered for single-node **PCIe multi-GPU** servers (2 / 4 / 8 GPUs). It eliminates PCIe switch and dual-socket NUMA bottlenecks without requiring NVLink, root privileges, or driver modifications.

### Core Features

- **Multi-Tier Collective Operator Matrix**: Automatically spans tiny-payload SM kernels (`UNSTAGED` / `STAGED`), medium-payload `STAGED_RING`, Copy Engine rings & **TP4 3-stream CE Butterfly**, and **TP8 Intra-Island CE + Cross-Island GPUDirect RDMA Ring**.
- **On-the-Fly Bit-Exact Lossless Codec**: Compresses BF16/FP16 exponent windows with a shared outlier pool inside CUDA Graph replay — cutting 256 MiB – 1 GiB AllReduce latency by **21.9% – 24.7% vs tuned NCCL** with zero quantization and automatic raw fallback.
- **1D Payload-Bytes Envelope Autotuner**: Discovers exact hardware algorithm crossovers via sparse anchor scans and secant bisection, compiling an Alignment-Pareto piecewise $\alpha\text{-}\beta$ lower envelope (**up to 5.25× faster on TP4 / 8.21× on TP8** than static heuristics).
- **Three-Tier Zero-Recompile Caching**: Combines in-process FFI handle reuse, **DeepJIT** atomic C++ disk caching (`builds == 0` on warm restarts), and persisted 1D envelope configs.
- **Drop-In & Self-Contained**: Pure `pip install` with bundled CUDA kernels and TVM-FFI bindings — no external collective framework dependency required.

---

## Performance Highlights

Measured on **8× NVIDIA L40S** (PCIe Gen4 x16, dual 4-GPU NUMA islands, BF16 CUDA Graph replay). Full tables & methodology in [docs/benchmarks/README.md](docs/benchmarks/README.md).

### 1. Multi-Tier AllReduce Crossover & 1D Lower Envelope (8 KiB – 256 MiB)

![Multi-Tier AllReduce Latency & 1D Envelope Crossover](docs/benchmarks/ar_crossover_tp4.svg)

### 2. Large-Tensor Lossless AllReduce vs Tuned NCCL (256 MiB – 1 GiB)

![Large-Tensor Lossless Codec vs Tuned NCCL](docs/benchmarks/lossless_vs_nccl.svg)

### Summary Table (8× NVIDIA L40S, BF16 CUDA Graph)

| Regime | Workload | Baseline / Tuned NCCL | `pcie-comm` Best | Gain |
| --- | --- | ---: | ---: | ---: |
| **Tiny / Small** | TP4 32 KiB AR | 20.6 µs *(static seed)* | **3.9 µs** (`v1 STAGED`) | **5.25× faster** |
| **Tiny / Small** | TP8 32 KiB AR | 43.3 µs *(static seed)* | **5.3 µs** (`v0 UNSTAGED`) | **8.21× faster** |
| **Medium–Large** | TP4 64 MiB AR | 6.73 ms *(static SM ring)* | **3.90 ms** (`v4 CE_RING`) / **3.16 ms** (`v9 CODEC`) | **1.72× – 2.13×** |
| **Large (256M–1G)** | TP2 1 GiB AR | 45.51 ms *(Tuned NCCL 2.32)* | **34.44 ms** (`Lossless Codec`) | **-24.3% (1.32×)** |
| **Large (256M–1G)** | TP4 1 GiB AR | 67.60 ms *(Tuned NCCL 2.32)* | **50.93 ms** (`Lossless Codec`) | **-24.7% (1.33×)** |
| **Large (256M–1G)** | TP8 1 GiB AR | 81.86 ms *(Tuned NCCL 2.32)* | **62.49 ms** (`Lossless Codec`) | **-23.7% (1.31×)** |

> **Note on Lossless Codec**: Speedup depends on tensor exponent distribution (BF16 normal & aligned-outlier activations/gradients achieve 22%–25% reduction; wide-exponent or FP16 tensors safely fall back to raw transport). `ws.tune()` evaluates codec alongside non-codec transports and picks the fastest winner automatically.

---

## System Architecture

```mermaid
flowchart TB
    subgraph API["User API (CUDA Graph & Eager — AR / AG / RS / Lossless AR)"]
        WS["Workspace: PcieIpc{AllReduce,AllGather,ReduceScatter} / LosslessAllReduce"]
    end

    subgraph MATRIX["Multi-Tier Communication Operator Matrix"]
        direction LR
        S["Small Payloads (<= 1 MiB)<br/>v0 UNSTAGED / v1 STAGED<br/>Direct SM P2P IPC"]
        M["Medium Payloads (1 - 4 MiB)<br/>v2 STAGED_RING<br/>v7 TP4 3-Stream CE Butterfly"]
        L["Large Payloads (>= 4 MiB)<br/>v4 CE_RING / v8 TP8 CE+RDMA Ring<br/>v9 Bit-Exact Lossless Codec"]
        S --> M --> L
    end

    subgraph CACHE["Three-Tier Caching & 1D Envelope Autotuner"]
        direction LR
        L1["L1: In-Process Cache<br/>Resolved Config & TVM-FFI Handles"]
        L2["L2: DeepJIT DiskCache<br/>Content-Hashed Atomic module.so"]
        L3["L3: 1D Envelope Config Cache<br/>Piecewise alpha-beta Lower Envelope"]
        L1 -.->|miss| L2
        L1 -.->|miss| L3
    end

    WS --> CACHE
    CACHE --> MATRIX
```

---

## Quickstart (30 Seconds)

### Requirements

- Linux with 2, 4, or 8 PCIe-connected NVIDIA GPUs supporting CUDA IPC / P2P
- Python 3.10+, PyTorch 2.5+ (CUDA build), CUDA Toolkit 12.x (`nvcc`), C++20 compiler (e.g., GCC 13+)

### Installation

```bash
git clone --recursive https://github.com/your-org/pcie-comm.git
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
    gathered = ag.all_gather(x)  # [world * 8, 4096]

with PcieIpcReduceScatterWorkspace(dist.group.WORLD, max_numel=8 * 4096, dtype=torch.bfloat16) as rs:
    shard = rs.reduce_scatter(gathered)  # [8, 4096]

dist.destroy_process_group()
```

### 2. Large-Tensor Lossless AllReduce (CUDA Graph)

```python
import torch
import torch.distributed as dist
from pcie_comm import LosslessAllReduceWorkspace, RdmaRingConfig

tp = dist.get_world_size()
rdma = RdmaRingConfig(("mlx5_0", "mlx5_1"), proxy_cpus=(28, 60)) if tp == 8 else None

x = torch.randn(1, 128 * 1024 * 1024, device="cuda", dtype=torch.bfloat16)  # 256 MiB
y = torch.empty_like(x)

ws = LosslessAllReduceWorkspace(dist.group.WORLD, x.numel(), rdma=rdma)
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

### 3. One-Click Benchmark vs NCCL

```bash
torchrun --standalone --nproc_per_node=4 benchmarks/bench_collectives.py \
  --ops ar,ag,rs --dtype bf16 --min-bytes 8K --max-bytes 64M \
  --tune --verify --output-md report.md --output-svg latency.svg
```

---

## Documentation

| Guide | Description |
| --- | --- |
| [docs/architecture.md](docs/architecture.md) | Operator matrix (`v0`–`v9`), TP4 CE Butterfly, TP8 RDMA Ring, Lossless Codec wire format, DeepJIT cache internals, and upstream provenance |
| [docs/tuning.md](docs/tuning.md) | 1D Payload-Bytes Lower-Envelope autotuner, cache key schemas, RDMA configuration, validation & code formatting |
| [docs/benchmarks/README.md](docs/benchmarks/README.md) | Complete L40S crossover tables, regret analysis, large-tensor NCCL comparisons, and distribution sensitivity |
| [benchmarks/README.md](benchmarks/README.md) | Reproducible `bench_collectives.py` CLI reference and recipes |

## License & Acknowledgments

Licensed under [Apache-2.0](LICENSE) (see [NOTICE](NOTICE)). Initial PCIe IPC collective primitives were adapted from [FlashInfer](https://github.com/flashinfer-ai/flashinfer), and disk artifact persistence builds on [DeepJIT](third_party/DeepJIT) as an unmodified submodule.
