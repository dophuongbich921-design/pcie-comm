<div align="center">

# pcie-comm

**面向 PCIe 多卡服务器的高性能 IPC 集合通信库：1D 包络自动调优、CE/RDMA 流水线与逐位无损压缩传输**

[![License](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg?logo=python&logoColor=white)](pyproject.toml)
[![CUDA](https://img.shields.io/badge/CUDA-12.x-76B900.svg?logo=nvidia&logoColor=white)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5%2B-EE4C2C.svg?logo=pytorch&logoColor=white)](pyproject.toml)
[![Language](https://img.shields.io/badge/Docs-English%20%7C%20%E4%B8%AD%E6%96%87-10b981.svg)](README.md)

[English](README.md) | [简体中文](README_zh.md)

</div>

---

`pcie-comm` 是一个独立维护、原生支持 CUDA Graph 的单机多卡 PCIe 集合通信库（支持 `AllReduce`、`AllGather`、`ReduceScatter`，覆盖 2 / 4 / 8 卡）。无需 NVLink、无需 root 权限或修改驱动，即可显著突破 PCIe Switch 与双路 NUMA 跨岛通信瓶颈。

### 核心特性

- **多级通信算子矩阵**：全尺寸自动覆盖小包 SM 内核（`UNSTAGED` / `STAGED`）、中包 `STAGED_RING`、Copy Engine Ring 与 **TP4 三流 CE 蝶形流水线**，以及 **TP8 岛内 CE + 跨岛 GPUDirect RDMA Ring**。
- **在线逐位无损压缩传输（Lossless Codec）**：在 CUDA Graph 内实时对 BF16/FP16 进行指数窗口压缩与共享异常值池编码——在 256 MiB – 1 GiB 大张量 AllReduce 上较**调优版 NCCL 延迟降低 21.9% – 24.7%**，零量化、零精度损失，不可压缩片段自动回退原始传输。
- **一维有效载荷下包络调优器（1D Envelope Autotuner）**：通过稀疏高对齐锚点扫描 + 割线法交叉点二分搜索，自动编译带整除分层的分段 $\alpha\text{-}\beta$ 下包络区间表，相比静态启发式策略最高提速 **5.25×（TP4）/ 8.21×（TP8）**。
- **三层零重编缓存架构**：结合进程内 FFI Handle 复用、**DeepJIT** 原子磁盘编译缓存（热重启 `builds == 0`）与持久化 1D 包络配置缓存。
- **独立分发、开箱即用**：内置全部 CUDA Kernel 与 TVM-FFI 绑定，一条 `pip install` 即可完成构建与运行，不依赖任何外部通信框架。

---

## 性能亮点（Performance Highlights）

以下数据实测于 **8× NVIDIA L40S**（PCIe Gen4 x16，双 4 卡 NUMA 岛，BF16 CUDA Graph 重放）。完整数据表与测试方法见 [docs/benchmarks/README.md](docs/benchmarks/README.md)。

### 1. 多级 AllReduce 延迟曲线：1D 下包络 vs NCCL（8 KiB – 256 MiB）

![Multi-Tier AllReduce Latency vs NCCL](docs/benchmarks/ar_crossover_tp4.svg)

### 2. 小张量（Decode 阶段）AllReduce vs NCCL（8 KiB – 512 KiB）

![Small-Payload AllReduce vs NCCL](docs/benchmarks/small_msg_vs_nccl.svg)

### 3. 大张量无损压缩 AllReduce vs 调优版 NCCL（256 MiB – 1 GiB）

![Large-Tensor Lossless Codec vs Tuned NCCL](docs/benchmarks/lossless_vs_nccl.svg)

### 核心收益汇总表（8× NVIDIA L40S，BF16 CUDA Graph vs NCCL 2.32.3）

| 负载区间 | 测试场景 | NCCL 2.32.3 | `pcie-comm` 最优 | 对比 NCCL 收益 |
| --- | --- | ---: | ---: | ---: |
| **小包（Decode）** | TP2 8 KiB / 128 KiB AR | 6.28 µs / 17.21 µs | **2.26 µs** / **7.30 µs** | **2.78× / 2.36× 提速** |
| **小包（Decode）** | TP4 8 KiB / 128 KiB AR | 8.73 µs / 23.42 µs | **3.23 µs** / **10.22 µs** | **2.71× / 2.29× 提速** |
| **小包（Decode）** | TP8 8 KiB / 128 KiB AR | 36.76 µs / 95.59 µs | **4.72 µs** / **12.38 µs** | **7.79× / 7.72× 提速** |
| **小包（Decode）** | TP8 512 KiB / 1 MiB AR | 179.78 µs / 347.84 µs | **48.97 µs** / **120.37 µs** | **3.67× / 2.89× 提速** |
| **中大包** | TP4 64 MiB AR | 4.55 ms | **3.16 ms**（`v9 CODEC`） | **1.44× 提速** |
| **大张量 (256M–1G)** | TP2 1 GiB AR | 45.51 ms *（调优 CTA）* | **34.44 ms**（`Lossless Codec`） | **延迟 -24.3%（1.32×）** |
| **大张量 (256M–1G)** | TP4 1 GiB AR | 67.60 ms *（调优 CTA）* | **50.93 ms**（`Lossless Codec`） | **延迟 -24.7%（1.33×）** |
| **大张量 (256M–1G)** | TP8 1 GiB AR | 81.86 ms *（调优 CTA）* | **62.49 ms**（`Lossless Codec`） | **延迟 -23.7%（1.31×）** |

> **关于无损压缩的适用说明**：压缩加速比取决于张量的指数分布（BF16 正态及含对齐异常值的激活/梯度可稳定降低 22%–25% 延迟；宽指数分布或 FP16 会安全回退到原始字节传输）。`ws.tune()` 会将无损 Codec 与非压缩传输同台竞技，自动按实测结果择优。

---

## 系统架构

![pcie-comm System Architecture](docs/architecture.svg)

---

## 快速上手（30 秒）

### 环境要求

- Linux，单机 2 / 4 / 8 张支持 CUDA IPC / P2P 的 NVIDIA GPU
- Python 3.10+、CUDA 版 PyTorch 2.5+、CUDA Toolkit 12.x（`nvcc`）、支持 C++20 的编译器（如 GCC 13+）

### 安装

```bash
git clone --recursive https://github.com/dophuongbich921-design/pcie-comm.git
cd pcie-comm
pip install -e ".[test]"
```

> 若克隆时未加 `--recursive`，请先执行 `git submodule update --init --recursive`。
> 若在 Conda 环境中安装了比系统更新的 GCC，建议先执行 `export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"`，确保 PyTorch 加载匹配的 `libstdc++`。

### 1. 最小运行示例（AR / AG / RS + 1D 包络调优）

使用 `torchrun --standalone --nproc_per_node=4 example.py` 启动：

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

# --- AllReduce ---
with PcieIpcAllReduceWorkspace(
    group=dist.group.WORLD,
    max_numel=16 * 4096,
    dtype=torch.bfloat16,
    tune_cache="./ar-envelope.json",
) as ws:
    ws.tune()  # 每台机器调优一次即可；生产环境省略此行，直接加载 tune_cache
    x = torch.randn(8, 4096, device="cuda", dtype=torch.bfloat16)
    y = ws.all_reduce(x)

# --- AllGather & ReduceScatter ---
with PcieIpcAllGatherWorkspace(dist.group.WORLD, max_numel=8 * 4096, dtype=torch.bfloat16) as ag:
    gathered = ag.all_gather(x)  # [world * 8, 4096]

with PcieIpcReduceScatterWorkspace(dist.group.WORLD, max_numel=8 * 4096, dtype=torch.bfloat16) as rs:
    shard = rs.reduce_scatter(gathered)  # [8, 4096]

dist.destroy_process_group()
```

### 2. 大张量无损传输 AllReduce（CUDA Graph）

```python
import torch
import torch.distributed as dist
from pcie_comm import LosslessAllReduceWorkspace, RdmaRingConfig

tp = dist.get_world_size()
rdma = RdmaRingConfig(("mlx5_0", "mlx5_1"), proxy_cpus=(28, 60)) if tp == 8 else None

x = torch.randn(1, 128 * 1024 * 1024, device="cuda", dtype=torch.bfloat16)  # 256 MiB
y = torch.empty_like(x)

ws = LosslessAllReduceWorkspace(dist.group.WORLD, x.numel(), rdma=rdma)
ws.all_reduce(x, y)  # CUDA Graph 捕获前先做一次预热与合法性检查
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

### 3. 一键对比评测（pcie-comm vs NCCL）

```bash
torchrun --standalone --nproc_per_node=4 benchmarks/bench_collectives.py \
  --ops ar,ag,rs --dtype bf16 --min-bytes 8K --max-bytes 64M \
  --tune --verify --output-md report.md --output-svg latency.svg
```

---

## 文档导航

| 文档 | 内容说明 |
| --- | --- |
| [docs/architecture.md](docs/architecture.md) | 算子候选矩阵（`v0`–`v9`）、TP4 CE 蝶形、TP8 RDMA Ring、无损 Codec 编码格式、DeepJIT 缓存边界与上游溯源 |
| [docs/tuning.md](docs/tuning.md) | 1D 有效载荷下包络调优器、缓存键设计、RDMA Ring 配置、多卡回归验证与代码格式化 |
| [docs/benchmarks/README.md](docs/benchmarks/README.md) | 完整的 8× L40S 交叉点实测表、静态策略 Regret 分析、大张量 NCCL 对照及分布敏感性说明 |
| [benchmarks/README.md](benchmarks/README.md) | 一键评测脚本 `bench_collectives.py` 参数说明与复现命令 |

## 许可证与致谢

本项目基于 [Apache-2.0](LICENSE) 开源（详见 [NOTICE](NOTICE)）。基础 PCIe IPC 通信原语移植并演进自 [FlashInfer](https://github.com/flashinfer-ai/flashinfer)，磁盘编译缓存复用未修改的 [DeepJIT](third_party/DeepJIT) 子模块。
