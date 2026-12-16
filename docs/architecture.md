# Architecture

`pcie-comm` is a standalone PCIe IPC collective communication library for single-node multi-GPU NVIDIA systems (TP2 / TP4 / TP8). It combines a multi-tier CUDA/Copy-Engine operator matrix, a bit-exact lossless transport codec, a 1D lower-envelope autotuner, and a three-tier caching stack backed by DeepJIT.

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
| `6` | `COPY_ENGINE_RING_MEMOP` | SM80+ ring with a CE stream write and local GPU wait-and-clear per piece | Up to 4 pieces / 256 threads |
| `7` | `COPY_ENGINE_BUTTERFLY` | TP4 butterfly with two reduce-scatter and two all-gather stages. The CE stream signals each piece in peer GPU memory. The caller stream consumes it with up to 32 CTAs for reduction or output copy. | 1 or 2 pieces |
| `9` | `LOSSLESS_CODEC` | **TP2 / TP4 / TP8**: On-the-fly bit-exact exponent compression + CE pipeline | Pieces / reduction grid |
| `10`, `11` | `LOSSLESS_ISLAND`, `LOSSLESS_ISLAND_STAGGERED` | TP8 BF16 4+4, local reduce-scatter, owner exchange, encoded quarter forwarding | Pieces / reduction grid |
| `12` | `LOSSLESS_ISLAND_3BIT` | TP8 BF16 4+4, same reduction tree with a 3-bit exponent code | Pieces / reduction grid |
| `13` | `LOSSLESS_PUSH` | TP4 or ordered TP8, BF16 ≥256 KiB, tiled SM exchange | Launch grid / CTA size |

TP4 `STAGED` and TP8 `UNSTAGED` distribute 512-byte stripes cyclically among four owners at and above 512 KiB. Smaller inputs keep contiguous ownership. The tuning envelope chooses among eligible algorithms, not fixed size bands.

### AllGather & ReduceScatter Candidates

- **AllGather (`PcieIpcAllGatherWorkspace`)**: raw `FLAT_PUSH` (TP4/8), `ISLAND_PUSH` (ID 9, ordered TP8), `RECURSIVE_DOUBLING` and `COPY_ENGINE` support BF16, FP16 and FP32. Raw CE on TP2/TP4 publishes one shard per rank and pulls peer shards directly into the output. TP8 uses the three-stage CE exchange. `LOSSLESS_PUSH` (ID 10) is BF16-only on TP4 and ordered TP8.
- **ReduceScatter (`PcieIpcReduceScatterWorkspace`)**: `FLAT_CYCLIC`, `FLAT_ONE_PACK`, `TOPOLOGY_CYCLIC`, `TOPOLOGY_ONE_PACK` (supports BF16, FP16, FP32).

---

## 2. High-Bandwidth Pipelines & Lossless Codec

TP8 uses CUDA IPC and PCIe peer access for its cross-island transports. When upgrading from the initial release, remove the `rdma=` argument and `RdmaRingConfig` import, then regenerate the tuning cache. The lossless workspace takes BF16 input. The general AllReduce workspace supports raw FP16 transport.

### TP4 Copy Engine Butterfly (`COPY_ENGINE_BUTTERFLY`)
- Shares GPU staging buffers via CUDA IPC handles exchanged once at workspace creation.
- During CUDA Graph replay, the copy stream writes a flag in peer GPU memory after each payload. The caller stream waits for and clears its local flag before consuming the piece.
- Writes reduced pieces directly into the user's PyTorch output tensor without a trailing full-tensor copy, requiring no pre-registered outputs, CPU proxy threads, or driver changes.
- Enabled by default on TP4 (`enable_pipeline=True`).

### SM tile push for inference

`LOSSLESS_PUSH` reuses the double-buffered SM staging area. Each warp moves 32 aligned 16-byte packs (256 BF16 values). A compact tile sends three 128-byte planes rather than four. The sign and mantissa are unchanged. Input magnitudes use BF16 bit codes `0x3900..0x40ff`. Partial and final sums use `0x3981..0x417f` plus a dedicated signed-zero code. A warp votes before encoding: one outlier, a nonfinite value or a collision with the reserved first word forces the **entire tile** to travel raw. The raw marker is `0xffffffff`; the displaced word lives in the destination's unused self slot, partitioned by source. Incomplete warps use the original 16-byte packs without a marker. The marker describes data, not readiness: CTA barriers publish with system-scope release/acquire, with 128-byte spacing between peer phase records.

| Stage | TP4 | Ordered TP8, ranks 0–3 and 4–7 |
| --- | --- | --- |
| AllGather push | Send one local shard to three peers | Also send once to the paired rank `rank ^ 4` |
| AllGather relay | None | Forward the paired shard within the island without re-encoding |
| AllReduce scatter | Each rank sends three quarters to their owners | Same per island, with matching quarters on paired owners |
| AllReduce SUM | Add in local rank order | Add within each island, exchange partial sums with `rank ^ 4`, then add the two sums |
| AllReduce broadcast | Each owner sends its quarter to its three peers | Same within each island |

TP8 AllReduce interleaves up to six waves. Phase `p` scatters wave `p`, reduces and exchanges `p−1`, and broadcasts `p−2` when present. Waves advance by whole grid strides so a producer, its barrier, and its final reader always have the same CTA index, even for an uneven last quarter. The first and last phases only synchronize island peers; middle phases include each paired owner. TP4 has no cross-island leg. AllGather reads the result in source-rank order. AllReduce preserves the chosen BF16 addition tree, not bitwise equality with another tree.

### Compressed AllGather

For BF16, the ordinary AllGather tuner also profiles `LOSSLESS_RING` (ID 3) and `LOSSLESS_RECURSIVE_DOUBLING` (ID 4). Both interpret `blocks` as piece count and `threads` as decode grid size. In the ring each rank sends to its next neighbor for W−1 hops. Each hop receives a different owner's encoded shard into a fresh bank, allowing forwarding and decoding to overlap. The ordinary workspace shares its W-bank allocation with the ordered TP8 relay candidates (IDs 5 and 6). A dedicated relay workspace uses six banks. On ordered TP8, `LOSSLESS_ROTATING_RING` (ID 7) sends each shard across the island boundary once. The cross-island edge rotates between local senders 3, 0, 1 and 2 in successive rounds, then all four send locally for three rounds. The dedicated rotating ring and the tunable AG workspace both use eight banks. [Routing table and measurements](benchmarks/tp8_rotating_ring/README.md). See the [TP8 schedules and L40S measurements](benchmarks/tp8_islands.md).

Each BF16 rank encodes its local shard into an IPC buffer once per call. In TP8 recursive doubling each rank first exchanges one wire image with rank XOR 4, then two with XOR 2, then four with XOR 1. With ranks 0–3 and 4–7 on separate islands, only the first stage crosses the island boundary. For a shard of size S made entirely of compact blocks, each direction carries 4 × (396/512) × S payload bytes, plus metadata. The robust format uses 404/512, and raw pieces and residual elements travel at full size.

The copy engine transfers a fixed prefix. On a separate stream a GPU kernel copies any remaining bytes and publishes the piece format and epoch after the payload reaches the peer. A separate stream copies the local shard and decodes directly into rank-major output during the final doubling stage. Each rank retains W/2 shared wire images and reuses final-stage receive banks once the receiving GPU acknowledges decoding the previous piece. The dedicated recursive-doubling workspace allocates 2, 3 and 6 local shard capacities plus 32 KiB per rank at TP2, TP4 and TP8, respectively.

### Lossless Transport Codec (`LosslessAllReduceWorkspace` & `LOSSLESS_CODEC`)
- Supports contiguous BF16, out-of-place `SUM`, and full CUDA Graph capture on TP2 / TP4 / TP8.
- **On-the-fly per-piece compression**:
  1. Inspects the actual exponent distribution of each 256-element block and selects an optimal exponent window (compact format: **396 B / 256 elements** vs 512 B raw).
  2. If outliers overflow the compact window, attempts a piece-wide **shared outlier pool** (**404 B / block**, averaging up to 6 outliers/block while allowing local bursts).
  3. If a piece still cannot be compressed, seamlessly transmits raw 512 B/block bytes.
- Every input bit is preserved identically (no quantization, no precision loss). Note that floating-point summation order may differ from NCCL, so results are numerically equivalent within FP rounding bounds rather than bitwise identical to NCCL's reduction tree.
- In TP4 AllReduce each piece is encoded in the first three stages. The owner sends its finished quarter to two peers. The other finished quarter is forwarded in its original format while the local decoder consumes it. The final receiver decodes the quarters independently, including their per-piece outlier pools and raw tails.
- For pieces up to 512 KiB, the CE prefix covers 404 bytes per complete block plus the raw tail. Longer pieces use 396 bytes per block plus the tail. A separate stream completes raw or pooled suffixes as needed and publishes readiness. The workspace joins this stream before reusing its buffers.
- Each rank clears its inbox and grants the next generation in one CTA. Standalone lossless workspaces accept `fuse_wait=True` to benchmark polling inside small decode grids (up to one quarter of the SM count in CTAs). The default uses a separate single-CTA wait.
- **TP8 optimization**: AllGather forwards already-encoded pieces directly while decoding progresses asynchronously, avoiding redundant re-packing.

| TP | Transport | Default Config | AllReduce staging per rank |
| ---: | --- | --- | --- |
| 2 | CUDA IPC + CE (no CPU proxy) | `pieces=16, grid=128` | `2×` input capacity + 32 KiB |
| 4 | CE Butterfly (no CPU proxy) | `pieces=4, grid=128` | `5×` input capacity + 32 KiB |
| 8 | CUDA IPC + CE, XOR 4/2/1 SUM | `pieces=2, grid=64` | `4×` input capacity + 32 KiB |

---

## 3. Three-Tier Caching & DeepJIT Integration

| Tier | Stored Artifact | Reuse Condition |
| --- | --- | --- |
| **L1: In-Process Cache** | Resolved launch configs, loaded `.so` modules, TVM-FFI handles | Same process & workspace |
| **L2: DeepJIT Disk Cache** | Compiled `module.so` + `signature.json` + `.committed` marker | Build signature matches & entry is committed |
| **L3: Autotune Config Cache** | 1D lower-envelope piecewise $\alpha\text{-}\beta$ table (`format_version: 3`) | Hardware, topology, dtype, capacity, and protocol version match |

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
| `MAX_JOBS` | Ninja parallel build jobs |

---

## 4. Source Code Map

| Component | Python Entrypoints | CUDA / C++ Entrypoints |
| --- | --- | --- |
| **AllReduce** | `pcie_comm/comm/pcie_ipc_ar.py` | `pcie_comm/include/pcie_comm/comm/pcie_ipc_all_reduce.cuh`, `pcie_comm/csrc/pcie_ipc_all_reduce.cu` |
| **TP4 Butterfly** | `pcie_comm/comm/pcie_ipc_pipeline.py` | `pcie_comm/csrc/pcie_ipc_pipeline.cu` |
| **Lossless Codec** | `pcie_comm/comm/pcie_ipc_lossless.py` | `pcie_comm/csrc/pcie_ipc_lossless_ce.cu`, `pcie_ipc_lossless_{codec,pooled}.cuh` |
| **SM tile transport** | AllReduce and AllGather workspace policies | `pcie_comm/include/pcie_comm/comm/pcie_ipc_lossless_push.cuh` |
| **AllGather** | `pcie_comm/comm/pcie_ipc_ag.py` | `pcie_comm/include/pcie_comm/comm/pcie_ipc_all_gather.cuh`, `pcie_comm/csrc/pcie_ipc_all_gather.cu` |
| **ReduceScatter** | `pcie_comm/comm/pcie_ipc_rs.py` | `pcie_comm/include/pcie_comm/comm/pcie_ipc_reduce_scatter.cuh`, `pcie_comm/csrc/pcie_ipc_reduce_scatter.cu` |
| **Copy Engine / Memop** | AR/AG workspaces & policies | `pcie_comm/include/pcie_comm/comm/pcie_ipc_ce_*.cuh` |
| **Runtime (IPC/Topology)** | `pcie_comm/comm/runtime/{ipc,lifecycle,topology,constants}.py` | `pcie_ipc_common.cuh` |
| **1D Envelope Autotuner** | `pcie_comm/comm/tuning/`, `pcie_comm/comm/*policy.py` | `pcie_comm/csrc/timing.cu` |
| **JIT & DeepJIT Cache** | `pcie_comm/jit/{comm,core}.py` | `csrc/deepjit_cache.cpp`, `pcie_comm/csrc/tvm_ffi_utils.h` |

---

## 5. Upstream Provenance & Licensing

- **FlashInfer** (pinned baseline commit `595bc5746cd57efc0006ff888b4bf8144f8235b9`, Apache-2.0): Initial PCIe IPC collective primitives, topology checks, and AutoTuner base were ported into this standalone repository. Original copyrights and notices are preserved in source headers, [`LICENSE`](../LICENSE), and [`NOTICE`](../NOTICE).
- **DeepJIT** (pinned submodule commit `cba802df081985141eeee36803685775c183a047`): Included unmodified under `third_party/DeepJIT/`. This repository's `LICENSE` does not re-license the submodule.
- **Maintenance Tools**: `UPSTREAM.json` tracks baseline file provenance; `tools/check_vendor.py` verifies provenance records; `tools/vendor_flashinfer.py` generates out-of-tree diff snapshots for manual upstream review.


### Large eager TP8 BF16 transport

AR ID 12 and AG ID 8 keep the island butterfly and rotating-ring schedules. Their optional mode 4 uses three exponent bitplanes for seven consecutive exponent values and an escape. Each 256-element tile stores 364 bytes including its original sign/mantissa bytes, code planes and exception-pool metadata. Warp-owned runs share a capacity of 12 extra exponent bytes per tile, giving 376 payload bytes per complete tile. A run that exceeds its capacity triggers the existing piece-wide pooled retry, followed by raw fallback if required. A partial final tile travels verbatim. Decoding restores the original bits; AR still rounds at the same BF16 tree additions. The diagnostic triple counts successful mode 4 encodes in its compact slot. [Large-message eager qualification](benchmarks/tp8_large_eager/README.md)
