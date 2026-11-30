"""Optional lossless BF16 collectives for large, compressible tensors.

Each invocation packs the current input on the GPU; pieces that cannot be
encoded travel as raw bytes. No values are quantized. Reduction order still
differs from NCCL, as with other floating-point collective algorithms.

TP2, TP4 and TP8 use CUDA IPC and copy engines.
"""

import functools

import torch
import torch.distributed as dist

from ..jit.core import JitSpec
from ._ag_rs.topology import resolve_pcie_ipc_ag_rs_topology
from .runtime.constants import CODEC_MAX_PIECES
from .runtime.lifecycle import bind_stream, joint_check
from .pcie_ipc_pipeline import PipelineWorkspace


@functools.cache
def get_lossless_module():
    name = "pcie_ipc_lossless_ce"
    return JitSpec(name, (name + ".cu",)).build_and_load()


class _LosslessWorkspace(PipelineWorkspace):
    _size_name = "pipeline_workspace_size"
    _supported_world_sizes = (2, 4, 8)

    def __init__(self, group, max_numel, *, fuse_wait=False, schedule=None):
        valid = (
            isinstance(max_numel, int)
            and 0 < max_numel <= ((1 << 63) - 1 - 32768) // self._capacity_factor
            and max_numel % 8 == 0
        )
        error = None
        if not valid:
            error = "max_numel must be a positive, representable multiple of 8"
        elif not isinstance(fuse_wait, bool):
            error = "fuse_wait must be a bool"
        elif schedule is not None and (
            not isinstance(schedule, str) or schedule not in self._island_schedules
        ):
            error = f"unknown {self._operation} schedule {schedule!r}"
        joint_check(
            group,
            dist.get_world_size(group),
            dict(
                error=error,
                fuse_wait=fuse_wait,
                schedule=schedule,
                max_numel=max_numel,
                operation=self._operation,
            ),
            "validating capacity",
            collective_name=self._operation,
        )
        if schedule is not None:
            device = torch.device("cuda", torch.cuda.current_device())
            placement = resolve_pcie_ipc_ag_rs_topology(group, device)
            if not placement.ordered_4plus4:
                raise ValueError(f"{schedule} requires ordered TP8 4+4 topology: {placement.reason}")
            self._launch_name = self._island_schedules[schedule]
        self.max_numel = max_numel
        self._bound_stream = None
        super().__init__(group, max_numel)
        if fuse_wait:
            self.module.enable_fused_wait(self._handle)

    def _load_module(self):
        return get_lossless_module()

    def _workspace_nbytes(self, max_numel):
        if not isinstance(max_numel, int) or max_numel <= 0 or max_numel % 8:
            raise ValueError("max_numel must be a positive multiple of 8")
        size = getattr(self.module, self._size_name)
        return size(max_numel, self.world_size)

    def _config(self, pieces, grid):
        grid = (64 if self.world_size == 8 else 128) if grid is None else grid
        pieces = {2: 16, 4: 4, 8: 2}[self.world_size] if pieces is None else pieces
        limit = CODEC_MAX_PIECES[self.world_size]
        if not isinstance(pieces, int) or not 0 < pieces <= limit or pieces & (pieces - 1):
            raise ValueError(f"pieces must be a power of two from 1 through {limit}")
        low, high = (4, 2048)
        if not isinstance(grid, int) or not low <= grid <= high:
            raise ValueError(f"grid must be an integer from {low} through {high}")
        return pieces, pieces + 128 * grid

    def supports(self, tensor, *, pieces=None, grid=None):
        """Check shape/device/dtype only; compression is checked on the GPU."""
        try:
            self._config(pieces, grid)
        except ValueError:
            return False
        return (
            self._handle is not None
            and tensor.device == self.device
            and tensor.dtype == torch.bfloat16
            and tensor.is_contiguous()
            and 0 < tensor.numel() <= self.max_numel
            and tensor.numel() % 8 == 0
        )

    def _run(self, inp, out, shape, pieces, grid):
        if self._handle is None:
            raise RuntimeError("lossless workspace has been destroyed")
        pieces, code = self._config(pieces, grid)
        if not self.supports(inp, pieces=pieces, grid=grid):
            raise ValueError("unsupported lossless input shape, capacity, device or dtype")
        if out is None:
            out = inp.new_empty(shape)
        if (
            out.shape != shape
            or out.dtype != inp.dtype
            or out.device != inp.device
            or not out.is_contiguous()
        ):
            raise ValueError("invalid lossless output shape, dtype, device or layout")
        begin, other = inp.data_ptr(), out.data_ptr()
        if (
            begin < other + out.numel() * out.element_size()
            and other < begin + inp.numel() * inp.element_size()
        ):
            raise ValueError("lossless input and output must not overlap")
        self._bound_stream = bind_stream(self.device, self._bound_stream, self._operation)
        self.launch(inp, out, code)
        return out

    def compression_mode_counts(self, *, pieces=None):
        """Return rank-local counts of (raw, compact, pooled) encodes in the last call.

        Pass the piece count used by that call. This synchronous diagnostic runs
        outside graph capture and timing regions. Forwarded images are counted
        only at their original encode.
        """
        if self._handle is None:
            raise RuntimeError("lossless workspace has been destroyed")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("codec diagnostics cannot run inside CUDA Graph capture")
        pieces, _ = self._config(pieces, 128)
        torch.cuda.synchronize(self.device)
        return tuple(self.module.pipeline_codec_modes(self._handle, pieces))

    def compression_stats(self, *, pieces=None):
        """Return (compressed, total) counts with the same contract as compression_mode_counts."""
        raw, compact, pooled = self.compression_mode_counts(pieces=pieces)
        return compact + pooled, raw + compact + pooled


class LosslessAllReduceWorkspace(_LosslessWorkspace):
    """Collectively owned, out-of-place SUM workspace for TP2, TP4 or TP8.

    Construction and destruction are collective, outside CUDA Graph capture.
    All ranks must call ``all_reduce`` with identical shape, dtype, pieces and
    grid settings, in the same order. Use one workspace per ordered stream;
    graph replays must be ordered with eager calls and other graph replays.
    Destroy captured graphs before collectively destroying the workspace.

    On verified TP8 4+4 placement, schedule="island" uses a cross-island
    owner exchange; "island_staggered" does the exchange in two waves.
    Can be used directly or as a PcieIpcAllReduceWorkspace tuning candidate.
    Speed depends on the actual tensor data; synthetic tuning samples cannot
    establish general performance for every model.
    The optional ``island_3bit`` schedule uses the same reduction tree with a narrow exponent code.
    Storage costs 2x/5x/4x input capacity for TP2/TP4/TP8, plus metadata.
    Pass fuse_wait=True to evaluate bounded-CTA polling in the decoder.
    Default pieces/grid are 16/128 for TP2, 4/128 for TP4 and 2/64 for TP8.
    """

    _island_schedules = {
        "island": "island_reduce", "island_staggered": "island_reduce_staggered",
        "island_3bit": "island_reduce_narrow",
    }

    def launch_island_narrow(self, inp, out, code):
        self._launch_named("island_reduce_narrow", inp, out, code)

    def launch_island(self, inp, out, code, stagger):
        name = "island_reduce_staggered" if stagger else "island_reduce"
        self._launch_named(name, inp, out, code)

    _operation = "lossless all_reduce"
    _capacity_factor = 10

    def all_reduce(self, inp, out=None, *, pieces=None, grid=None):
        """Enqueue out-of-place SUM on the current stream."""
        return self._run(inp, out, inp.shape, pieces, grid)


class LosslessAllGatherWorkspace(_LosslessWorkspace):
    """Rank-major, bit-exact AllGather over CUDA IPC (TP2/4/8).

    max_numel is the largest local input. Each rank encodes its shard once per
    call. Recursive doubling forwards wire images and decodes into rank-major output.
    Pass fuse_wait=True to evaluate bounded-CTA polling in the decoder.
    On verified TP8 4+4 placement, schedule="relay_one" or "relay_two" selects
    the bridge count and uses six shard capacities per rank. ``schedule="rotating_ring"``
    uses eight shard capacities and rotates the cross-island sender over four rounds.
    ``rotating_ring_3bit`` uses that schedule with a narrow exponent code.
    All ranks must agree on input shape, dtype, pieces and grid. Construction
    and destruction are collective. Use one ordered stream per workspace.
    """

    _island_schedules = {
        "relay_one": "island_gather_one", "relay_two": "island_gather_two",
        "rotating_ring": "rotating_ring_gather",
        "rotating_ring_3bit": "rotating_ring_gather_narrow",
    }

    def __init__(self, group, max_numel, *, fuse_wait=False, schedule=None):
        if isinstance(schedule, str) and schedule in ("rotating_ring", "rotating_ring_3bit"):
            self._size_name = "gather_ring_workspace_size"
            self._init_name = "gather_ring_init"
            self._capacity_factor = 16
        super().__init__(group, max_numel, fuse_wait=fuse_wait, schedule=schedule)

    def launch_relay(self, inp, out, code, two):
        name = "island_gather_two" if two else "island_gather_one"
        self._launch_named(name, inp, out, code)

    _operation = "lossless all_gather"
    _capacity_factor = 12
    _size_name = "gather_workspace_size"
    _init_name = "gather_init"
    _launch_name = "pipeline_all_gather"

    def all_gather(self, inp, out=None, *, pieces=None, grid=None):
        """Concatenate equal rank-local tensors along their first dimension."""
        if inp.ndim == 0:
            raise ValueError("all_gather input must have at least one dimension")
        shape = (self.world_size * inp.shape[0], *inp.shape[1:])
        return self._run(inp, out, shape, pieces, grid)


class _TunableLosslessAllGatherWorkspace(LosslessAllGatherWorkspace):
    """One ring-sized slab supports the compressed AG schedules during tuning and replay."""

    _capacity_factor = 16
    _size_name = "gather_ring_workspace_size"
    _init_name = "gather_ring_init"

    def launch_ring(self, inp, out, code):
        self._launch_named("pipeline_all_gather_ring", inp, out, code)

    def launch_rotating_ring(self, inp, out, code):
        self._launch_named("rotating_ring_gather", inp, out, code)

    def launch_rotating_ring_narrow(self, inp, out, code):
        self._launch_named("rotating_ring_gather_narrow", inp, out, code)
