# vLLM 集成与调优指南

`pcie-comm` 内置了独立的 vLLM AllReduce 适配器 [`pcie_comm.integrations.vllm`](../pcie_comm/integrations/vllm.py)（`VllmPcieIpcAllReduce`），不依赖 `flashinfer` 运行时，且 `apache-tvm-ffi` 依赖下限已放宽至 `>=0.1.11,<0.2`，可直接与锁定 `apache-tvm-ffi==0.1.11` 的 vLLM（如 `0.32.0+cu129`）同环境共存。

---

## 1. 两个必须解耦的 token 上限：工作区容量 vs. Eager / CUDA Graph 分界

将 `pcie-comm` 接入 vLLM 时，必须区分 **IPC 工作区容量** 和 **CUDA Graph / Eager 分界 token**：

| 配置项 | 参数 / 环境变量 | 典型值 | 作用说明 |
| --- | --- | --- | --- |
| **工作区最大 token 数** | `max_tokens` / `PCIE_COMM_VLLM_MAX_TOKENS`（兼容 `VLLM_PCIE_MAX_TOKENS`） | `8196`（与 `--max-num-batched-tokens` 对齐） | 决定 IPC 缓冲区容量 `max_numel = workspace_max_tokens * hidden_dim` 以及预准备形状。超出 `max_numel` 的张量会由 `all_reduce()` 返回 `None`，自动回退至 PyNCCL。 |
| **预设档位（Preset Tiers）** | `preset_tiers`（`DEFAULT_PRESET_TOKEN_TIERS`） | `(128, 256, 512, 1024, 2048, 4096, 8192, 16384)` | 当 `max_tokens > 0` 时，自动将所有 `<= max_tokens` 的预设档位与 `capture_sizes` 合并，**同时保留精确值 `max_tokens` 本身**，避免非 2 的幂上限（如 `8196`）被截断为 `8192`。 |
| **Eager / CUDA Graph 分界 token** | `cudagraph_max_batch` / `PCIE_COMM_VLLM_CUDAGRAPH_MAX_BATCH`（兼容 `VLLM_PCIE_CUDAGRAPH_MAX_BATCH`） | `512`（默认自动取 `max(capture_sizes)`） | 传给 `ws.tune(..., cudagraph_max_batch=...)`：`<=` 该阈值的批次（decode）走 **CUDA Graph 重放** 调优包络，`>` 该阈值的批次（长 prefill）走 **Eager 直发** 调优包络（计入主机发射开销）。设为 `0` 表示全部 Eager，设为 `"auto"` 表示 `<= 512` 且 `< 64 MiB` 走 Graph。 |

### 为什么要解耦这两个上限？

- 如果只按 CUDA Graph 上限（如 `512`）分配工作区，8196-token 的长 prefill 会因超过 `max_numel` 回退到 PyNCCL，prefill 完全吃不到加速。
- 将工作区扩到 `8196`、同时保持 `cudagraph_max_batch=512` 后：
  - **Decode 阶段（`<= 512` tokens）**：在 CUDA Graph 捕获/重放中命中 Graph 调优包络（通常为 `STAGED`）。
  - **Prefill 阶段（`> 512` 且 `<= 8196` tokens）**：在 Eager 执行中命中大包调优包络（BF16 下通常为 `LOSSLESS_CODEC`），同时避免把大张量错误地用 Graph 模式测速。

---

## 2. 安装与编译器注意事项

```bash
# 在已有 vLLM 环境（如 vLLM 0.32.0+cu129, apache-tvm-ffi==0.1.11）中安装
git clone --recursive https://github.com/dophuongbich921-design/pcie-comm.git
cd pcie-comm

# DeepJIT 编译需要支持 C++20 <format> 的编译器（GCC 13+）。
# 若宿主机默认是 GCC 11，请显式指定用户目录或 Conda 中的 GCC 13+：
export CC=/path/to/gcc-13 CXX=/path/to/g++-13
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"

pip install --no-build-isolation -e .
```

---

## 3. 在 vLLM 中接入 `VllmPcieIpcAllReduce`

```python
import torch
from pcie_comm.integrations.vllm import VllmPcieIpcAllReduce

comm = VllmPcieIpcAllReduce(
    group=tp_group,
    device=device,
    hidden_dim=hidden_size,
    dtype=torch.bfloat16,
    capture_sizes=cudagraph_capture_sizes,  # 例如 [1, 2, 4, ..., 512]
    max_tokens=8196,                        # 传 None 则读取 PCIE_COMM_VLLM_MAX_TOKENS
    cudagraph_max_batch=None,               # 默认取 max(capture_sizes) == 512
    tune_group=tp_cpu_group,
)

# 在 communicator 的 all_reduce() 中调用：
def all_reduce(inp: torch.Tensor) -> torch.Tensor:
    out = comm.all_reduce(inp)
    if out is not None:
        return out
    return default_pynccl_all_reduce(inp)
```

### 典型 `vllm serve` 启动配置（TP4 · 8196 Prefill + 512 Graph）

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

## 4. 适用范围、回退规则与可观测性

满足以下条件时由 `pcie-comm` 处理，否则 `comm.all_reduce(inp)` 返回 `None` 交由 PyNCCL 回退：
- `world_size` 为 `2 / 4 / 8`，`dtype` 为 `torch.bfloat16` 或 `torch.float16`（不满足时初始化即置 `comm.disabled = True` 并记录 `comm.disabled_reason`）；
- 输入张量非标量（`ndim >= 1`）、连续、起始地址和字节数均按 16 字节对齐、位于 `comm.device`、dtype 与 `hidden_dim` 匹配，且 `0 < inp.numel() <= comm.config.max_numel`。

启动时 rank 0 会明确打印当前生效的 `pcie-comm` 版本号、TP 数、dtype、`workspace_max_tokens`、`max_numel`、`cudagraph_max_batch`、预准备的 `batches` 列表以及 `tune_cache` 路径。运行期间可通过 `comm.hit_count` / `comm.fallback_count` 查看命中与回退次数（热路径零同步、零日志开销）。

---

## 5. 参考实测数据（4× L40S PCIe, TP4）

测试环境：4× NVIDIA L40S（PCIe），vLLM `0.32.0+cu129`，`max_num_batched_tokens=8196`，`workspace_max_tokens=8196`，`cudagraph_max_batch=512`，输入 8196 tokens（单请求 prefill 取 12 条中位数；满批 decode ITL 取 192 个稳态步的 P50）。其中 `Qwen3.5-27B-FP8` 在 L40S 上走 Marlin FP8 权重压缩路径，AllReduce 张量仍为 BF16。

| 模型（TP4） | 指标 | 默认 PyNCCL | `pcie-comm` | 时延降幅 |
| --- | --- | ---: | ---: | ---: |
| Qwen3.5-27B BF16 | 服务端 Prefill（8196 tok） | 1328.21 ms | **1214.19 ms** | **-8.58%** |
| Qwen3.5-27B BF16 | 稳态 Decode ITL P50（Batch 16 / 32 / 48 / 64） | 30.16 / 37.15 / 46.71 / 53.31 ms | **27.91 / 33.50 / 41.58 / 48.63 ms** | **-7.46% 至 -10.98%** |
| Qwen3.5-27B-FP8 | 服务端 Prefill（8196 tok） | 1359.77 ms | **1246.74 ms** | **-8.31%** |
| Qwen3.5-27B-FP8 | 稳态 Decode ITL P50（Batch 1 / 16 / 32 / 48 / 64） | 13.36 / 21.86 / 28.59 / 36.54 / 43.47 ms | **12.37 / 19.66 / 25.05 / 31.66 / 38.86 ms** | **-7.38% 至 -13.35%** |
