<div align="center">

# pcie-comm

**面向 PCIe 多卡服务器的高性能 IPC 集合通信库：1D 包络自动调优、CE 流水线与逐位无损压缩传输**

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

- **多级通信算子矩阵**覆盖小包 SM 内核（`UNSTAGED` / `STAGED`）、中包 `STAGED_RING`、Copy Engine Ring、TP4 双流 CE 蝶形流水线，以及压缩 ring 和压缩递归倍增 AllGather。
- **在线逐位无损压缩传输（Lossless Codec）**：在 CUDA Graph 内实时对 BF16 进行指数窗口压缩与共享异常值池编码——历史基准中，在两卡和四卡 L40S 上，每卡 256 MiB – 1 GiB 的 BF16 randn AllReduce 较**调优版 NCCL 2.29.7 延迟降低 27.8%–31.2%**，零量化、零精度损失，不可压缩片段自动回退原始传输。
- **一维有效载荷下包络调优器（1D Envelope Autotuner）**：通过稀疏高对齐锚点扫描 + 割线法交叉点二分搜索，自动编译带整除分层的分段 $\alpha\text{-}\beta$ 下包络区间表，相比静态启发式策略最高提速 **5.25×（TP4）/ 8.21×（TP8）**。
- **三层零重编缓存架构**：结合进程内 FFI Handle 复用、**DeepJIT** 原子磁盘编译缓存（热重启 `builds == 0`）与持久化 1D 包络配置缓存。
- **独立分发、开箱即用**：内置全部 CUDA Kernel 与 TVM-FFI 绑定，一条 `pip install` 即可完成构建与运行，不依赖任何外部通信框架。

---

## 性能

[TP4 / TP8 推理实测](docs/benchmarks/inference_push.md) 同时对比默认 NCCL 和调优后的旧版，分别报告 CUDA Graph 重放与单次 eager 延迟。该报告里的 AllGather 字节数指每卡的完整输出，不是单卡输入分片。

NVIDIA L40S · PCIe Gen4 x16 · BF16 · CUDA Graph 重放。[测试方法](docs/benchmarks/README.md)

![TP4 各算法的 AllReduce 延迟曲线、实测下包络与 NCCL 对照](docs/benchmarks/ar_crossover_tp4.svg)

![两卡、四卡与八卡的小包 AllReduce 延迟](docs/benchmarks/small_msg_vs_nccl.svg)

![BF16 randn 大张量无损 AllReduce 与调优版 NCCL 的延迟对比](docs/benchmarks/lossless_vs_nccl.svg)

![两卡、四卡与八卡的小包 AllGather 延迟](docs/benchmarks/ag_small_vs_nccl.svg)

![BF16 randn 大张量 AllGather 与调优版 NCCL 的延迟对比](docs/benchmarks/ag_large_vs_nccl.svg)

---

## 系统架构

![pcie-comm System Architecture](docs/architecture.svg)

---

## 快速上手（30 秒）

### 环境要求

- Linux，单机 2 / 4 / 8 张支持 CUDA IPC / P2P 的 NVIDIA GPU
- Python 3.10+、CUDA 版 PyTorch 2.5+、`apache-tvm-ffi>=0.1.11,<0.2`、CUDA Toolkit 12.x（`nvcc`）、支持 C++20 `<format>` 的编译器（如 GCC 13+）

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
    ws.tune()  # Tune once per machine. Subsequent runs can load tune_cache directly.
    x = torch.randn(8, 4096, device="cuda", dtype=torch.bfloat16)
    y = ws.all_reduce(x)

# --- AllGather & ReduceScatter ---
with PcieIpcAllGatherWorkspace(dist.group.WORLD, max_numel=8 * 4096, dtype=torch.bfloat16) as ag:
    ag.tune()  # Compare raw transport, compressed ring, and compressed doubling on this machine.
    gathered = ag.all_gather(x)  # [world * 8, 4096]

with PcieIpcReduceScatterWorkspace(dist.group.WORLD, max_numel=8 * 4096, dtype=torch.bfloat16) as rs:
    shard = rs.reduce_scatter(gathered)  # [8, 4096]

dist.destroy_process_group()
```

AllReduce 调优默认在每卡输入达到 64 MiB 或 batch 超过 512 时使用 Eager 测速，并计入 CPU 发射开销。其他尺寸使用 CUDA Graph 重放测速。可用 `ws.tune([4096], cudagraph_max_batch=256)` 匹配部署阈值，设为 0 则全部使用 Eager。所有 rank 需传入相同阈值。

在 TP2、TP4、TP8 上，BF16 `ag.all_gather(x)` 按本地分片大小选用调优结果。没有匹配的调优缓存时使用原始传输。各 CE 压缩算法共用一块额外暂存区，每个 rank 占用 `world_size × max_numel × 2` 字节加 32 KiB。FP16 和 FP32 使用原始传输。如需直接使用压缩递归倍增并节省 TP4、TP8 的暂存空间，可使用 `LosslessAllGatherWorkspace(group, max_numel)`。

**升级后请重新调优。** TP4 和按 4+4 排列的 TP8 可为 BF16 AllReduce、AllGather 选择 `LOSSLESS_PUSH`，`blocks` 和 `threads` 仍表示 CUDA 启动网格。无损指传输逐位还原，不保证不同 SUM 加法顺序的舍入结果相同。TP8 AllGather 还支持原始传输 `FLAT_PUSH`，有序 4+4 可用 `ISLAND_PUSH`。传入 `enable_codec=False` 可关闭压缩传输。构造 AllGather 时可按推理方式指定 `tune_mode="graph"` 或 `"eager"`。捕获前在所有 rank 调用 `prepare()`，复用对齐且与输入不重叠的 `out=` 缓冲区。详见[调优指南](docs/tuning.md)。

### 2. 大张量无损传输 AllReduce（CUDA Graph）

```python
import torch
import torch.distributed as dist
from pcie_comm import LosslessAllReduceWorkspace

x = torch.randn(1, 128 * 1024 * 1024, device="cuda", dtype=torch.bfloat16)  # 256 MiB
y = torch.empty_like(x)

ws = LosslessAllReduceWorkspace(dist.group.WORLD, x.numel())
ws.all_reduce(x, y)  # Warm up and validate the call before CUDA Graph capture.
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

### 3. vLLM 集成（预设档位与 Eager / CUDA Graph 分界）

使用 `pcie_comm.integrations.vllm.VllmPcieIpcAllReduce` 可将**工作区最大 token 数**（`PCIE_COMM_VLLM_MAX_TOKENS`，自动合并默认预设档位 `(128, 256, 512, 1024, 2048, 4096, 8192, 16384)` 与精确上限值，如 `8196`）和 **Eager / CUDA Graph 分界 token**（`PCIE_COMM_VLLM_CUDAGRAPH_MAX_BATCH`，默认取 `max(capture_sizes)`，如 `512`）解耦。完整接入代码、回退规则与 4× L40S 实测数据见 [docs/vllm_integration_zh.md](docs/vllm_integration_zh.md)。

### 4. 一键对比评测（pcie-comm vs NCCL）

```bash
torchrun --standalone --nproc_per_node=4 benchmarks/bench_collectives.py \
  --ops ar,ag,rs --dtype bf16 --min-bytes 8K --max-bytes 64M \
  --tune --verify --output-md report.md --output-svg latency.svg
```

---

## 文档导航

### 按算法找源码图解

在下列源码中搜索配置名即可找到函数旁的英文图解。图中 `R0` 表示逻辑 rank 0，`C1` 表示输入的第 1 号分块（从 0 编号），`CTA` 表示一个 CUDA 线程块，`bank` 表示暂存区中的一个独立区域。

| 算子 | 配置名 | 源码图解 |
| --- | --- | --- |
| AllReduce · SM | `UNSTAGED`、`STAGED`、`STAGED_RING`、`FLAT_STAGED` | 同一配置在 TP2、TP4、TP8 的数据路线，分块归属与屏障。[SM 内核](pcie_comm/include/pcie_comm/comm/pcie_ipc_all_reduce.cuh) |
| AllReduce · CE | `COPY_ENGINE_RING`、`COPY_ENGINE_RING_MEMOP`、`COPY_ENGINE_ISLAND` | 部分和逐跳传递、两种到达通知、跨岛原地相加前的等待。[CE 环和双岛](pcie_comm/include/pcie_comm/comm/pcie_ipc_ce_ring.cuh) |
| AllReduce · 蝶形 | `COPY_ENGINE_BUTTERFLY` | 用四段数据跟踪 R0 在四次交换中分别发送、接收和保留什么。[TP4 蝶形](pcie_comm/csrc/pcie_ipc_pipeline.cu) |
| AllReduce · 压缩 | `LOSSLESS_CODEC` | TP2、TP8 在每一级编码新的部分和，TP4 按半段和四分段完成归约与分发。[压缩 AllReduce](pcie_comm/csrc/pcie_ipc_lossless_ce.cu) |
| AllGather · 原始传输 | `FLAT_PUSH`、`RECURSIVE_DOUBLING`、`COPY_ENGINE` | TP4 多目标推送、SM 的 XOR 对端选择、TP8 CE 的暂存次序与输出重排。[原始 AllGather](pcie_comm/include/pcie_comm/comm/pcie_ipc_all_gather.cuh) |
| AllGather · 压缩 | `LOSSLESS_RING`、`LOSSLESS_RECURSIVE_DOUBLING` | 对照 TP8 七跳与三阶段交换，跟踪分片来源、解码位置和接收槽复用。[压缩 AllGather](pcie_comm/csrc/pcie_ipc_lossless_ce.cu) |
| ReduceScatter | `FLAT_CYCLIC`、`FLAT_ONE_PACK`、`TOPOLOGY_CYCLIC`、`TOPOLOGY_ONE_PACK` | 按目的地分片的归约，尾批空线程的屏障，以及 TP8 两个配对 owner 的分工。[ReduceScatter 内核](pcie_comm/include/pcie_comm/comm/pcie_ipc_reduce_scatter.cuh) |

要看普通调用如何选中这些内核，可从两个工作区的 `_launch` 开始。压缩路径里的 `piece` 是独立决定编码格式的传输分片，其中每 256 个 BF16 元素组成一个完整编码块。[AllReduce 分派](pcie_comm/comm/pcie_ipc_ar.py) · [AllGather 分派](pcie_comm/comm/pcie_ipc_ag.py) · [编码格式与原始回退](pcie_comm/include/pcie_comm/comm/pcie_ipc_lossless_pooled.cuh)

### 设计与验证

| 文档 | 内容说明 |
| --- | --- |
| [docs/architecture.md](docs/architecture.md) | 算子候选矩阵（`v0`–`v13`）、TP4 CE 蝶形、TP8 AllGather、无损 Codec 编码格式、DeepJIT 缓存边界与上游溯源 |
| [docs/tuning.md](docs/tuning.md) | 1D 有效载荷下包络调优器、缓存键设计、TP8 rank 排布、多卡回归验证与代码格式化 |
| [docs/vllm_integration_zh.md](docs/vllm_integration_zh.md) | 独立 vLLM 适配器（`VllmPcieIpcAllReduce`）、预设档位与精确上限合并、Eager / CUDA Graph 分界 token 配置与实测数据 |
| [docs/benchmarks/README.md](docs/benchmarks/README.md) | AllReduce 与 AllGather 图表的硬件配置、计时方法、正确性校验和读图说明 |
| [benchmarks/README.md](benchmarks/README.md) | 一键评测脚本 `bench_collectives.py` 参数说明与复现命令 |

## 许可证与致谢

本项目基于 [Apache-2.0](LICENSE) 开源（详见 [NOTICE](NOTICE)）。基础 PCIe IPC 通信原语移植并演进自 [FlashInfer](https://github.com/flashinfer-ai/flashinfer)，磁盘编译缓存复用未修改的 [DeepJIT](third_party/DeepJIT) 子模块。
