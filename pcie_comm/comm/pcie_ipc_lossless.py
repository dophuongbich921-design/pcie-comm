"""Optional lossless BF16/FP16 AllReduce for large, compressible tensors.

Each invocation packs the current input on the GPU; pieces that cannot be
encoded travel as raw bytes. No values are quantized. Reduction order still
differs from NCCL, as with other floating-point collective algorithms.

TP2/TP4 use CUDA IPC and copy engines without a CPU proxy. TP8 requires an
explicit two-island InfiniBand configuration and keeps two CPU proxies.
"""

import functools

import torch
import torch.distributed as dist

from ..jit.core import JitSpec
from .runtime.lifecycle import bind_stream, joint_check
from .pcie_ipc_pipeline import PipelineWorkspace, RdmaRingConfig


@functools.cache
def get_lossless_module(rdma=False):
    name = "pcie_ipc_lossless_rdma" if rdma else "pcie_ipc_lossless_ce"
    return JitSpec(name, (name + ".cu",), rdma=rdma).build_and_load()


class LosslessAllReduceWorkspace(PipelineWorkspace):
    """Collectively owned, out-of-place SUM workspace for TP2, TP4 or TP8.

    Construction and destruction are collective, outside CUDA Graph capture.
    All ranks must call ``all_reduce`` with identical shape, dtype, pieces and
    grid settings, in the same order. Use one workspace per ordered stream;
    graph replays must be ordered with eager calls and other graph replays.
    Destroy captured graphs before collectively destroying the workspace.

    Can be used directly or as a PcieIpcAllReduceWorkspace tuning candidate.
    Speed depends on the actual tensor data; synthetic tuning samples cannot
    establish general performance for every model.
    Storage costs 4x input capacity for TP2 and 6x for TP4/TP8, plus metadata.
    Default pieces/grid are 16/128 for TP2, 4/128 for TP4 and 2/64 for TP8.
    """

    _supported_world_sizes = (2, 4, 8)

    def __init__(self, group, max_numel, *, rdma: RdmaRingConfig | None = None):
        valid = (
            isinstance(max_numel, int)
            and 0 < max_numel <= ((1 << 63) - 1 - 32768) // 12
            and max_numel % 8 == 0
        )
        joint_check(
            group,
            dist.get_world_size(group),
            dict(
                error=None
                if valid
                else "max_numel must be a positive, representable multiple of 8",
                max_numel=max_numel,
                rdma=rdma,
            ),
            "validating capacity and transport",
            collective_name="lossless AllReduce",
        )
        self.max_numel = max_numel
        self._bound_stream = None
        super().__init__(group, max_numel, "lossless", rdma=rdma)

    def _load_module(self):
        return get_lossless_module(self.rdma)

    def _workspace_nbytes(self, max_numel):
        if not isinstance(max_numel, int) or max_numel <= 0 or max_numel % 8:
            raise ValueError("max_numel must be a positive multiple of 8")
        if self.rdma:
            return self.module.pipeline_workspace_size(max_numel)
        return self.module.pipeline_workspace_size(max_numel, self.world_size)

    def _config(self, pieces, grid):
        grid = (64 if self.world_size == 8 else 128) if grid is None else grid
        pieces = {2: 16, 4: 4, 8: 2}[self.world_size] if pieces is None else pieces
        limit = {2: 64, 4: 16, 8: 4}[self.world_size]
        if (
            not isinstance(pieces, int)
            or not 0 < pieces <= limit
            or pieces & (pieces - 1)
        ):
            raise ValueError(f"pieces must be a power of two from 1 through {limit}")
        low, high = (32, 1024) if self.rdma else (4, 2048)
        if not isinstance(grid, int) or not low <= grid <= high:
            raise ValueError(f"grid must be an integer from {low} through {high}")
        return pieces, pieces + 128 * grid

    def supports(self, tensor, *, pieces=None, grid=None):
        """Check shape/device/dtype only; compression is checked on the GPU."""
        try:
            pieces, _ = self._config(pieces, grid)
        except ValueError:
            return False
        divisor = (1 if self.world_size == 2 else self.world_size) * pieces * 256
        return (
            self._handle is not None
            and tensor.device == self.device
            and tensor.dtype in (torch.bfloat16, torch.float16)
            and tensor.is_contiguous()
            and 0 < tensor.numel() <= self.max_numel
            and tensor.numel() % divisor == 0
        )

    def all_reduce(self, inp, out=None, *, pieces=None, grid=None):
        """Enqueue SUM, including packing, transport and unpacking, on the stream.

        ``out`` must have matching shape/dtype/device and may not overlap input.
        When omitted, a new output is allocated (including during capture).
        No CPU inspection of tensor data occurs here or during graph replay.
        """
        if self._handle is None:
            raise RuntimeError("lossless workspace has been destroyed")
        pieces, code = self._config(pieces, grid)
        if not self.supports(inp, pieces=pieces, grid=grid):
            raise ValueError(
                "unsupported lossless input shape, capacity, device or dtype"
            )
        if out is None:
            out = torch.empty_like(inp)
        if (
            out.shape != inp.shape
            or out.dtype != inp.dtype
            or out.device != inp.device
            or not out.is_contiguous()
        ):
            raise ValueError(
                "output must match the contiguous input's shape, dtype and device"
            )
        begin, other, size = (
            inp.data_ptr(),
            out.data_ptr(),
            inp.numel() * inp.element_size(),
        )
        if begin < other + size and other < begin + size:
            raise ValueError("lossless input and output must not overlap")
        self._bound_stream = bind_stream(
            self.device, self._bound_stream, "lossless all_reduce"
        )
        super().launch(inp, out, code)
        return out

    def compression_stats(self, *, pieces=None):
        """Synchronize and report (compressed pieces, total pieces) from the last call.

        Diagnostic only; it must not be used inside capture or a timed replay.
        Pass the same piece count as the last invocation.
        """
        if self._handle is None:
            raise RuntimeError("lossless workspace has been destroyed")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("compression_stats cannot run inside CUDA Graph capture")
        pieces, _ = self._config(pieces, 128)
        torch.cuda.synchronize(self.device)
        return tuple(self.module.pipeline_codec_stats(self._handle, pieces))
