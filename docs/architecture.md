# Architecture

`pcie-comm` is a standalone PCIe IPC collective communication library for single-node multi-GPU NVIDIA systems (TP2 / TP4 / TP8). It combines a multi-tier CUDA/Copy-Engine/RDMA operator matrix, a bit-exact lossless transport codec, a 1D lower-envelope autotuner, and a three-tier caching stack backed by DeepJIT.

---

## 1. Multi-Tier Communication Operator Matrix

### AllReduce Candidates

| Variant ID | Name | Regime & Mechanism | `blocks` / `threads` Meaning |
| ---: | --- | --- | --- |
| `0` | `UNSTAGED` | Tiny payloads (≤ 16 KiB): direct SM peer reads/writes without staging copy | Launch grid / CTA size |
| `1` | `STAGED` | Small payloads (16 KiB – 1 MiB): staged IPC buffer P2P exchange + SM reduce | Launch grid / CTA size |
| `2` | `STAGED_RING` | Medium payloads (1 – 3 MiB): ring-based SM staged exchange | Launch grid / CTA size |
| `3` | `FLAT_STAGED` | Flat staged SM exchange (8-GPU topology) | Launch grid / CTA size |
| `4` | `COPY_ENGINE_RING` | Large payloads (≥ 3 MiB): Copy Engine ring transfers + SM reduction | Pipeline pieces / CTA size |
| `5` | `COPY_ENGINE_ISLAND` | Island-aware Copy Engine reduction (dual-island 8-GPU) | Pipeline pieces / CTA size |
| `6` | `COPY_ENGINE_MEMOP` | Hardware `cuStreamWriteValue` / `cuStreamWaitValue` memop sync | Pipeline pieces / CTA size |
| `7` | `COPY_ENGINE_BUTTERFLY` | **TP4**: 2-stage RS + 2-stage AG butterfly over 3 streams (send / notify / reduce); direct SM write to output tensor | 1 or 2 pieces |
| `8` | `COPY_ENGINE_RDMA_RING` | **TP8**: Intra-island CE + cross-island GPUDirect RDMA piece-pipelined ring | 1 or 2 pieces |
| `9` | `LOSSLESS_CODEC` | **TP2 / TP4 / TP8**: On-the-fly bit-exact exponent compression + CE/RDMA pipeline | Pieces / reduction grid |

### AllGather & ReduceScatter Candidates

- **AllGather (`PcieIpcAllGatherWorkspace`)**: `FLAT_PUSH`, `RECURSIVE_DOUBLING`, `COPY_ENGINE` (supports BF16, FP16, FP32).
- **ReduceScatter (`PcieIpcReduceScatterWorkspace`)**: `FLAT_CYCLIC`, `FLAT_ONE_PACK`, `TOPOLOGY_CYCLIC`, `TOPOLOGY_ONE_PACK` (supports BF16, FP16, FP32).

---

## 2. High-Bandwidth Pipelines & Lossless Codec

### TP4 Copy Engine Butterfly (`COPY_ENGINE_BUTTERFLY`)
- Shares GPU staging buffers via CUDA IPC handles exchanged once at workspace creation.
- Inside CUDA Graph capture, separates Copy Engine pushes, per-piece GPU synchronization flags, and butterfly SM reductions across three streams.
- Writes reduced pieces directly into the user's PyTorch output tensor without a trailing full-tensor copy, requiring no pre-registered outputs, CPU proxy threads, or driver changes.
- Enabled by default on TP4 (`enable_pipeline=True`).

### TP8 Intra-Island CE + Cross-Island RDMA Ring (`COPY_ENGINE_RDMA_RING`)
- Designed for dual-socket 8-GPU PCIe nodes (ranks 0–3 on Island 0, ranks 4–7 on Island 1) where cross-socket PCIe/UPI bandwidth is the bottleneck.
- Uses Copy Engine transfers within each 4-GPU island and GPUDirect RDMA (InfiniBand LID/RC via `libibverbs`) across islands via two lightweight CPU proxy threads.
- Does **not** require GPU doorbell mapping privileges or root/driver configuration.
- Only JIT modules compiled with RDMA enabled link against `libibverbs`; TP2/TP4 and non-RDMA TP8 builds have zero verbs dependency.
- Each prepared pipeline reserves `4 × max_input_bytes + 256 B` of IPC-shared GPU staging memory per rank.

### Lossless Transport Codec (`LosslessAllReduceWorkspace` & `LOSSLESS_CODEC`)
- Supports contiguous BF16 / FP16, out-of-place `SUM`, and full CUDA Graph capture on TP2 / TP4 / TP8.
- **On-the-fly per-piece compression**:
  1. Inspects the actual exponent distribution of each 256-element block and selects an optimal exponent window (compact format: **396 B / 256 elements** vs 512 B raw).
  2. If outliers overflow the compact window, attempts a piece-wide **shared outlier pool** (**404 B / block**, averaging up to 6 outliers/block while allowing local bursts).
  3. If a piece still cannot be compressed, seamlessly transmits raw 512 B/block bytes.
- Every input bit is preserved identically (no quantization, no precision loss). Note that floating-point summation order may differ from NCCL, so results are numerically equivalent within FP rounding bounds rather than bitwise identical to NCCL's reduction tree.
- **TP8 optimization**: AllGather forwards already-encoded pieces directly while decoding progresses asynchronously, avoiding redundant re-packing.

| TP | Transport | Default Config | Extra Workspace Memory |
| ---: | --- | --- | --- |
| 2 | CUDA IPC + CE (no CPU proxy) | `pieces=16, grid=128` | `4×` input capacity + 32 KiB |
| 4 | CE Butterfly (no CPU proxy) | `pieces=4, grid=128` | `6×` input capacity + 32 KiB |
| 8 | Intra-island CE + Cross-island RDMA Ring (2 CPU proxies) | `pieces=2, grid=64` | `6×` input capacity + 32 KiB |

---

## 3. Three-Tier Caching & DeepJIT Integration

| Tier | Stored Artifact | Reuse Condition |
| --- | --- | --- |
| **L1: In-Process Cache** | Resolved launch configs, loaded `.so` modules, TVM-FFI handles | Same process & workspace |
| **L2: DeepJIT Disk Cache** | Compiled `module.so` + `signature.json` + `.committed` marker | Build signature matches & entry is committed |
| **L3: Autotune Config Cache** | 1D lower-envelope piecewise $\alpha\text{-}\beta$ table (`format_version: 2`) | Hardware, topology, dtype, capacity, and protocol version match |

### DeepJIT Boundary
- Reuses `third_party/DeepJIT`'s native C++ `DiskCache`, content hashing, `fsync`, temporary directory cleanup, commit markers, and atomic directory publish.
- A lightweight `pybind11` adapter (`csrc/deepjit_cache.cpp`) bridges the Python TVM-FFI builder to `DiskCache`. Because communication modules include host-side workspace lifecycle and Copy Engine scheduling, modules are compiled as TVM-FFI `.so` libraries rather than raw cubins.
- A standalone `csrc/compat/deep_jit/utils/exception.hpp` replaces Linux `elfutils` backtraces with standard C++ exceptions so no extra system libraries are required; the `third_party/DeepJIT` submodule itself is unmodified.
- **Build Signature** covers: source & transitive header contents, target CUDA arch, NVCC/C++ compiler versions, compiler/linker flags, relevant env vars, Python ABI, PyTorch/CUDA/TVM-FFI versions, and FFI headers.
- **Concurrency**: Concurrent cold-start ranks may compile in private temp dirs and race on atomic publish; subsequent restarts achieve `builds == 0` with 100% disk cache hits.

### Cache Directory Layout & Environment Variables

```text
~/.cache/pcie_comm/
├── autotune/                        # Persisted 1D envelope JSON files
└── jit/
    ├── cache/pcie_ipc_all_reduce.<digest>/
    │   ├── module.so
    │   ├── signature.json
    │   └── .committed
    └── tmp/                         # Auto-cleaned after build/exit
```

| Environment Variable | Description |
| --- | --- |
| `PCIE_COMM_CACHE_DIR` | Root cache directory (default: `~/.cache/pcie_comm`) |
| `PCIE_COMM_AUTOTUNE_DIR` | Autotune config directory (default: `<root>/autotune`) |
| `PCIE_COMM_JIT_CACHE_DIR` | JIT cache path; supports colon-separated `writable:readonly` search paths |
| `DJ_JIT_CACHE_DIR` | Fallback compatibility alias when `PCIE_COMM_JIT_CACHE_DIR` is unset |
| `TVM_FFI_CUDA_ARCH_LIST` | Explicit CUDA arch targets (e.g., `"8.9"`, `"9.0"`, `"12.0"`) |
| `PCIE_COMM_EXTRA_CFLAGS` / `CUDAFLAGS` / `LDFLAGS` | Additional C++ / NVCC / linker flags |
| `PCIE_COMM_VERBS_INCLUDE` / `PCIE_COMM_VERBS_LIBRARY` | Custom `libibverbs` header/library paths for TP8 RDMA |
| `MAX_JOBS` | Ninja parallel build jobs |

---

## 4. Source Code Map

| Component | Python Entrypoints | CUDA / C++ Entrypoints |
| --- | --- | --- |
| **AllReduce** | `pcie_comm/comm/pcie_ipc_ar.py` | `pcie_comm/include/pcie_comm/comm/pcie_ipc_all_reduce.cuh`, `pcie_comm/csrc/pcie_ipc_all_reduce.cu` |
| **TP4 Butterfly / TP8 RDMA** | `pcie_comm/comm/pcie_ipc_pipeline.py` | `pcie_comm/csrc/pcie_ipc_pipeline.cu` |
| **Lossless Codec** | `pcie_comm/comm/pcie_ipc_lossless.py` | `pcie_comm/csrc/pcie_ipc_lossless_{ce,rdma}.cu`, `pcie_ipc_lossless_{codec,pooled}.cuh` |
| **AllGather** | `pcie_comm/comm/pcie_ipc_ag.py` | `pcie_comm/include/pcie_comm/comm/pcie_ipc_all_gather.cuh`, `pcie_comm/csrc/pcie_ipc_all_gather.cu` |
| **ReduceScatter** | `pcie_comm/comm/pcie_ipc_rs.py` | `pcie_comm/include/pcie_comm/comm/pcie_ipc_reduce_scatter.cuh`, `pcie_comm/csrc/pcie_ipc_reduce_scatter.cu` |
| **Copy Engine / Memop** | AR/AG workspaces & policies | `pcie_comm/include/pcie_comm/comm/pcie_ipc_ce_*.cuh` |
| **Runtime (IPC/Topology)** | `pcie_comm/comm/runtime/{ipc,lifecycle,topology,constants}.py` | `pcie_ipc_common.cuh` |
| **1D Envelope Autotuner** | `pcie_comm/comm/tuning/`, `pcie_comm/comm/*policy.py`, `pcie_comm/autotuner/` | `pcie_comm/csrc/timing.cu` |
| **JIT & DeepJIT Cache** | `pcie_comm/jit/{comm,core}.py` | `csrc/deepjit_cache.cpp`, `pcie_comm/csrc/tvm_ffi_utils.h` |

---

## 5. Upstream Provenance & Licensing

- **FlashInfer** (pinned baseline commit `595bc5746cd57efc0006ff888b4bf8144f8235b9`, Apache-2.0): Initial PCIe IPC collective primitives, topology checks, and AutoTuner base were ported into this standalone repository. Original copyrights and notices are preserved in source headers, [`LICENSE`](../LICENSE), and [`NOTICE`](../NOTICE).
- **DeepJIT** (pinned submodule commit `cba802df081985141eeee36803685775c183a047`): Included unmodified under `third_party/DeepJIT/`. This repository's `LICENSE` does not re-license the submodule.
- **Maintenance Tools**: `UPSTREAM.json` tracks baseline file provenance; `tools/check_vendor.py` verifies provenance records; `tools/vendor_flashinfer.py` generates out-of-tree diff snapshots for manual upstream review.
