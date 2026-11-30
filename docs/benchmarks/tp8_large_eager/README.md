# TP8 大消息 BF16 eager 调优验收

2026-11-24，8 张 L40S，PCIe Gen4 x16，每岛 4 张卡。使用普通账号、主机已有 PyTorch 2.13.0+cu126 和 NCCL 2.32.3。消息大小均指**每卡输入**。公共 benchmark 的 AG 命令行参数按总输出计，因此 2 GiB 对应每卡 256 MiB。

## 计时口径

每项比较均直接调用 PyTorch NCCL 或 pcie-comm，双方均预分配输入和输出。CPU 从发起一次调用前开始计时，到当前 CUDA stream 同步完成为止。只在计时区间外为 NCCL 原地 AllReduce 和 PCIe AR 恢复同一份 rank-local 输入。记录每个 rank 的单调用中位数，再取最慢 rank。主对照使用 4 次预热、15 次样本。各 rank 用种子 1234 + rank 独立生成 FP32 normal 并转 BF16，也按位验证 AllGather、按 FP32 误差界验证 AR。编译、调优、数值检查、格式统计和缓存 IO 均在验收计时之外。

调优在 [64, 256] MiB 区间枚举所有符合条件的候选，先筛选，再按逐调用同步的 eager 墙钟耗时比较入围者，生成性能包络。计时调用不传显式 launch config。首次进程先测 NCCL，新进程读同一缓存，先测 PCIe。两次都在 PyTorch CUDA Graph capture/replay 入口设置失败检查。eager 调优没有进入 graph 路径。

## 编码格式和原实现对照

AR ID 12 沿用原岛蝶形的 BF16 归约树。AG ID 8 沿用轮换 ring 的 owner 和传输顺序。两者的 wire mode 4 对每个 256 BF16 元素的块保存全部符号和尾数，用 3 位代码表示连续 7 档指数或一个逃逸标记。每块 364 B 主记录，warp 处理的一组块共享按每块 12 B 预留的原指数池。完整块平均占 **376 B**，比原 compact 的 396 B 少 **5.05%**。异常池耗尽时，整个 piece 转入既有 pooled 重试；尾块仍按原 BF16 字节发送。公开的三项计数将 mode 4 记在 compact 内。 [打包和解码](../../../pcie_comm/include/pcie_comm/comm/pcie_ipc_lossless_narrow.cuh)

同进程交替测量原/新格式，保留相同调度。每个测试点扫描 pieces 2、4 和 grid 64、128。两轮次序相反，每轮有 7 次计时。表中为各格式最快配置的两轮中位数（ms）。下一节给出公共调优器与缓存重载的结果。

| 每卡输入 | 原 AR | 新 AR | NCCL AR | 原轮换 AG | 新轮换 AG | NCCL AG |
|---:|---:|---:|---:|---:|---:|---:|
| 64 MiB | 5.243 | 4.950 | 5.303 | 15.935 | 15.138 | 21.237 |
| 128 MiB | 10.263 | 9.731 | 10.521 | 31.576 | 30.046 | 42.363 |
| 256 MiB | 20.273 | 19.204 | 21.014 | 63.150 | 60.603 | 84.652 |

## 公共 tuner 与新进程重载

同一行的配置来自公开 tuner。表内时间（ms）取新进程反序重载的结果。

| 每卡输入 | AR 配置（ID / pieces / grid） | AR / NCCL | AG 配置（ID / pieces / grid） | AG / NCCL |
|---:|---|---:|---|---:|
| 64 MiB | v12 b2 t128 | 4.964 / 5.270 | v8 b2 t256 | 15.204 / 21.242 |
| 128 MiB | v12 b2 t128 | 9.823 / 10.490 | v8 b2 t64 | 30.223 / 42.347 |
| 256 MiB | v12 b2 t64 | 19.277 / 20.925 | v8 b2 t64 | 60.873 / 84.670 |

沿用同一 eager 缓存测试每 256 个元素有五个离群值的输入。AR 和 AG 的三个尺寸均命中新格式（统计记入 compact）；该构造在上一代编码器上会选择 pooled。真正进入 mode 2 的情况由专门的指数间隔验证输入覆盖。

首次 AG 调优的 rank 0 已完成测量、写出缓存与 JSON 后，有一个 worker 在 NCCL 退出阶段停滞。结束残余测试进程后，benchmark 增加了写完报告后的 rank 同步；逆序新进程重载和离群输入复测独立完成。

## 512 MiB 默认 API

独立程序用默认构造参数建立 workspace，直接调用 `ws.tune(min_bytes=512 << 20, max_bytes=512 << 20)`。既没有指定战术 ID，也没有设置 `tune_mode` 或 `cudagraph_max_batch`。对该进程的 PyTorch 图捕获/回放入口设置失败检查。新进程加载相同容量的缓存，并使用仓库验收脚本检查缓存区间、实际配置和 NCCL 对照。

| 每卡 512 MiB | 默认 tune() | 新进程重载 ms | 同轮 NCCL ms | NCCL / PCIe |
|---|---|---:|---:|---:|
| AR | v12 / 2 / 64 | 38.281 | 41.938 | 1.096× |
| AG | v8 / 2 / 64 | 121.400 | 168.682 | 1.389× |

额外复查清除了进程内的 NCCL 调试和 socket 接口筛选变量，再加载原 64–256 MiB 缓存。三个尺寸的 AR 和 AG 均保留同一战术 ID，且各自时延仍低于同轮默认 NCCL。

## 正确性

仅用 eager 运行混合模式、非对齐输入输出、rank 到达扰动和尾块检查。另测试每卡 64 MiB + 16 B 的工作区容量，随调用改变长度、输入分布和 pieces。每次按 512 KiB/卡在 CPU 构造参考，检查全部输出 BF16 位、输入哈希和输出边界保护字。窄编码单独验证了 7 档指数窗口溢出、14 档 pooled 重试成功的输入。

## 默认 NCCL 环境的最终复查

清除本次测试进程的 NCCL 日志与 socket 网卡筛选变量，再从同一组缓存加载。保留默认算法、协议和通道设置。以下两侧均为单次 eager 调用的最大 rank 中位数，单位 ms。

| 每卡输入 | AR | NCCL AR | NCCL / AR | AG | NCCL AG | NCCL / AG |
|---:|---:|---:|---:|---:|---:|---:|
| 64 MiB | 4.935 | 5.275 | 1.069× | 15.101 | 21.232 | 1.406× |
| 128 MiB | 9.765 | 10.515 | 1.077× | 30.191 | 42.408 | 1.405× |
| 256 MiB | 19.329 | 20.977 | 1.085× | 60.826 | 84.624 | 1.391× |
| 512 MiB | 38.421 | 41.966 | 1.092× | 126.158 | 169.202 | 1.341× |

512 MiB AG 的这项额外复查有一次 NCCL 初始化超时，未产生计时样本。显式为每个 rank 绑定当前 CUDA 设备后，在同样未设置 NCCL 调试与接口筛选变量的环境中完成独立复测。

## 复现公共入口

在已有 CUDA 环境下运行。首次生成缓存，随后在新进程中使用同一个 workspace 容量、拓扑与缓存路径。省略 `--mode` 的 benchmark 也默认使用 eager。

```bash
torchrun --standalone --nproc-per-node=8 benchmarks/bench_collectives.py \
  --ops ar --sizes 64M,128M,256M --dtype bf16 --mode eager --verify \
  --warmup 4 --iters 15 --tune --tune-cache-dir ./eager-cache --output-json ar-tune.json
torchrun --standalone --nproc-per-node=8 benchmarks/bench_collectives.py \
  --ops ar --sizes 64M,128M,256M --dtype bf16 --mode eager --verify \
  --warmup 4 --iters 15 --pcie-first --tune-cache-dir ./eager-cache --output-json ar-reload.json
torchrun --standalone --nproc-per-node=8 benchmarks/bench_collectives.py \
  --ops ag --sizes 512M,1G,2G --dtype bf16 --mode eager --verify \
  --warmup 4 --iters 15 --tune --tune-cache-dir ./eager-cache --output-json ag-tune.json
torchrun --standalone --nproc-per-node=8 benchmarks/bench_collectives.py \
  --ops ag --sizes 512M,1G,2G --dtype bf16 --mode eager --verify \
  --warmup 4 --iters 15 --pcie-first --tune-cache-dir ./eager-cache --output-json ag-reload.json
```

使用 `--distribution pooled` 并复用缓存，可测每块有五个指数离群值的输入。这个名字描述输入构造，实际模式以结果 JSON 的 `encoded_pieces` 为准。正式比速覆盖可压缩输入，实际模型的结果取决于指数分布和拓扑。

要将“新算法能被选中且快于 NCCL”作为本机验收条件，可运行下列检查。它调用默认公共工作区，核对实际 dispatch 三元组和覆盖该尺寸的实测缓存区间，并在 CUDA Graph capture/replay、数值不符、选型不符或时延未胜出时返回失败。各尺寸和工作区容量独立，示例缓存专用于每卡 512 MiB。

```bash
torchrun --standalone --nproc-per-node=8 benchmarks/check_tp8_eager_selection.py \
  --op ag --per-rank-mib 512 --cache ag-512.json --output ag-fit-check.json --tune
torchrun --standalone --nproc-per-node=8 benchmarks/check_tp8_eager_selection.py \
  --op ag --per-rank-mib 512 --cache ag-512.json --output ag-reload-check.json
```

AR 使用 `--op ar` 和单独的缓存文件。模型实际使用的 rank 分组、dtype 和工作区容量应和调优时一致。若所有尺寸都直接发射，可对 AG 设置构造参数 `tune_mode="eager"`，对 AR 设置 `ws.tune(cudagraph_max_batch=0)`。
