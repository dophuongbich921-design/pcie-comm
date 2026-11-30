# TP8 BF16 AllGather 轮换跨岛发送卡

2026-11-24，8 × NVIDIA L40S，PCIe Gen4 x16。逻辑 ranks 0–3、4–7 各在一个 PCIe switch 下。以普通用户在已有 CUDA 环境运行。每卡输入 64 MiB 时，公共调优器选择了 `LOSSLESS_ROTATING_RING`（ID 7）、2 pieces、grid 128，实测 15.979 ms。新进程重载缓存为 15.980 ms，同轮默认 NCCL 为 20.967 ms。

## 路由与工作区

每张卡每轮向一个 peer 发送一张已编码分片的 wire image，并从一个 peer 接收。各卡的本地编号沿 0→1→2→3→0 前进。前四轮把一个本地编号的出边切到另一岛，在两个方向各发送一个本岛原始分片。表中是逻辑轮次。每片通过既有 epoch/mode 协议确认就绪，各 rank 独立推进。

| 轮次 | 从 ranks 0–3 跨岛 | 从 ranks 4–7 跨岛 | 其他发送卡 |
|---|---|---|---|
| 1 | 3→4 | 7→0 | 本岛发送 |
| 2 | 0→5 | 4→1 | 本岛发送 |
| 3 | 1→6 | 5→2 | 本岛发送 |
| 4 | 2→7 | 6→3 | 本岛发送 |
| 5–7 | 无 | 无 | 全部本岛发送 |

接收槽按轮次编号，转发时按原始 owner 找到源槽和原始 mode，最终按 owner 写入 output。每卡发送 7W，跨岛每方向合计 4W，原来 8 卡有序 ring 的跨岛量为每方向 7W。以等长 wire image 计。该路径复用原 ring 的八个 payload bank 和 32 KiB 元数据。每卡 64 MiB 输入对应 512 MiB + 32 KiB 专用 codec 工作区，另计 input/output。调优器通过已验证的单机有序 TP8 拓扑和 BF16 检查后才纳入此战术。[CUDA 实现](../../../pcie_comm/include/pcie_comm/comm/pcie_ipc_lossless_islands.cuh)

## 配对带宽与端到端对照

每卡用一条 CUDA stream 往一个 IPC peer 写 25,952,256 B，从同一主机门闩放行后计时。八张卡都发送等量 payload，各目的地址只有一个写入者。测试次序随机，跨岛发送卡的本地编号随试次轮换。每次对照原始发送者逐位校验，表中为 12 次最慢发送卡耗时的中位数。

| 每岛的跨岛发送卡数 | 每次最慢发送卡 |
|---:|---:|
| 0 | 1.008 ms |
| 1 | 1.167 ms |
| 2 | 1.673 ms |
| 4，跨岛后本地编号加一 | 3.326 ms |
| 4，XOR 4 | 3.326 ms |

四卡跨岛时每方向传输的总字节也是单卡跨岛时的四倍。应用到 collective，轮换发送卡能够在四轮内尽早注入全部远端分片，并给其他发送卡安排岛内流量。

在 16、64 MiB 各自扫描 1/2/4 pieces 和 grid 64/256，对每条路线选最快测试点，再交替正序和逆序做四轮复测。每个点取 15 次 CUDA Graph replay 的最大 rank 中位数，各 replay 含四次 AG。以下为四轮中位数，单位 ms。所有配置都对相同 normal 输入逐位校验。

| 每卡输入 | 原 ring | 固定桥 | 正向轮换 | 反向轮换 | 默认 NCCL |
|---|---:|---:|---:|---:|---:|
| 16 MiB | 4.332 | 4.186 | 4.217 | 4.194 | 5.250 |
| 64 MiB | 16.948 | 16.274 | 15.958 | 15.974 | 20.911 |

库中纳入正向轮换一项。两种轮换在 64 MiB 的四轮中位数只差 0.015 ms；固定桥的 16 MiB 结果略好，64 MiB 结果落后。原 ring 仍可由调优器选取。

## 公共 API 的尺寸和格式边界

以下使用集成后的公共 AllGather workspace 显式选择配置。两条 PCIe 路径均为 2 pieces、grid 128、四轮，结果为 ms。每次计时均通过位级校验。

| 每卡 normal 输入 | 原 ring | 轮换 ring | 默认 NCCL |
|---:|---:|---:|---:|
| 1 MiB | 0.432 | 0.424 | 0.359 |
| 4 MiB | 1.190 | 1.232 | 1.320 |
| 8 MiB | 2.246 | 2.242 | 2.629 |
| 16 MiB | 4.382 | 4.201 | 5.250 |
| 32 MiB | 8.491 | 8.127 | 10.482 |
| 64 MiB | 16.972 | 16.010 | 20.930 |

64 MiB 全 pooled 输入两轮中位数为 **19.933 → 17.736 ms**，默认 NCCL 为 **20.989 ms**。全 raw 输入为 **30.065 → 22.668 ms**，NCCL 为 **20.981 ms**。两种特制输入的 16 个编码结果均核实为对应格式。调优器的 normal BF16 探针与业务数据的压缩率可能不同。

混合格式压力测试使用最大每卡 1,048,584 个 BF16 元素，覆盖尾块、短于 codec block 的 piece、非对齐视图、rank 到达扰动和输入随 graph replay 改变。主循环配置 1000 replays，每卡累计 2074 次结果检查，八卡均观测到 raw、compact、pooled。另在同一张 CUDA Graph 中切换原 ring、doubling、relay 和新战术，逐位对照 NCCL。

## 复现

在已有的非 root CUDA 环境下，从仓库根目录操作。通用 benchmark 的 `--sizes 512M` 对 AG 表示总输出，其中每卡输入为 64 MiB。第二条命令从已有缓存加载。

```bash
torchrun --standalone --nproc-per-node=8 benchmarks/bench_collectives.py \
  --ops ag --sizes 512M --dtype bf16 --mode graph --graph-steps 4 \
  --iters 15 --warmup 3 --verify --tune --tune-cache-dir ./bench-cache

torchrun --standalone --nproc-per-node=8 benchmarks/bench_collectives.py \
  --ops ag --sizes 512M --dtype bf16 --mode graph --graph-steps 4 \
  --iters 15 --warmup 3 --verify --tune-cache-dir ./bench-cache

torchrun --standalone --nproc-per-node=8 tools/validate_lossless_ar.py \
  --op ag --schedule rotating_ring --numel 1048584 --replays 1000
```

专用 API 可使用 `LosslessAllGatherWorkspace(group, max_numel, schedule="rotating_ring")`。所有 rank 共同构造、销毁 workspace。
