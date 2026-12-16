"""Shared workspace and autotuned dispatch for PCIe IPC AllReduce."""

import functools
from types import SimpleNamespace
from typing import Dict, List, Literal, Optional, Sequence, Tuple, Union

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from ..jit.comm import gen_pcie_ipc_comm_module
from ..utils import register_custom_op
from .pcie_ipc_lossless import LosslessAllReduceWorkspace
from .pcie_ipc_pipeline import PipelineWorkspace
from .pcie_ipc_policy import (
    IpcLaunchConfig,
    IpcVariant,
    _CODEC_VARIANTS,
    _ISLAND_CODEC_VARIANTS,
    _is_launchable,
    get_pcie_ipc_launch_config,
)
from .pcie_ipc_topology import resolve_pcie_ipc_profile
from .pcie_ipc_tuning import (
    AllReduceTuningAdapter,
    TUNE_REPEAT,
    TUNE_WARMUP,
    default_cache_path,
)
from .runtime.constants import AR_MAX_BLOCKS, PACK_BYTES
from .runtime.ipc import create_shared_buffer, free_shared_buffer
from .runtime.lifecycle import bind_stream, joint_check, release_workspace
from .tuning import CompiledEnvelope, EnvelopeTuningState

_SUPPORTED_WORLD_SIZES = (2, 4, 8)
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)


@functools.cache
def get_pcie_ipc_comm_module():
    module = gen_pcie_ipc_comm_module().build_and_load()

    @register_custom_op("pcie_comm::pcie_ipc_workspace_size", mutates_args=[])
    def workspace_size(world_size: int, max_numel: int, elem_size: int, max_blocks: int) -> int:
        return module.pcie_ipc_workspace_size(world_size, max_numel, elem_size, max_blocks)

    @register_custom_op("pcie_comm::pcie_ipc_init", mutates_args=["ipc_ptrs"])
    def init(
        ipc_ptrs: List[int],
        rank: int,
        max_numel: int,
        elem_size: int,
        max_blocks: int,
    ) -> int:
        return module.pcie_ipc_init(ipc_ptrs, rank, max_numel, elem_size, max_blocks)

    @register_custom_op("pcie_comm::pcie_ipc_dispose", mutates_args=["handle"])
    def dispose(handle: int) -> None:
        module.pcie_ipc_dispose(handle)

    @register_custom_op("pcie_comm::pcie_ipc_all_reduce", mutates_args=["out"])
    def all_reduce(
        handle: int,
        inp: torch.Tensor,
        out: torch.Tensor,
        blocks: int,
        threads: int,
        variant: int,
        enable_pdl: bool,
    ) -> None:
        module.pcie_ipc_all_reduce(handle, inp, out, blocks, threads, variant, enable_pdl)

    return SimpleNamespace(
        workspace_size=workspace_size,
        init=init,
        dispose=dispose,
        all_reduce=all_reduce,
        memop_supported=module.pcie_ipc_memop_supported,
        set_memop_enabled=module.pcie_ipc_set_memop_enabled,
    )


class PcieIpcAllReduceWorkspace:
    """Shared workspace for out-of-place PCIe IPC all-reduce.

    Allocates one IPC-shared slab per rank and dispatches SM, Copy Engine,
    CE butterfly pipeline, or Lossless Codec kernels. Call :meth:`tune` once
    per machine to find exact payload crossover points and persist a piecewise
    Hockney lower-envelope table.
    """

    def __init__(
        self,
        group: ProcessGroup,
        max_numel: int,
        dtype: torch.dtype = torch.bfloat16,
        max_blocks: int = AR_MAX_BLOCKS,
        profile: Optional[str] = None,
        tune_batches: Optional[Sequence[int]] = None,
        tune_cache: Optional[str] = None,
        enable_pipeline: bool = True,
        enable_codec: Optional[bool] = None,
    ) -> None:
        self._pipeline = None
        self.pipeline_supported = False
        self.pipeline_signature = ()
        self._codec = None
        self.codec_supported = False
        self.codec_signature = ()
        self._ipc_ptrs: Optional[List[int]] = None
        self._handle: Optional[int] = None
        self.group = group
        self.rank = dist.get_rank(group=group)
        self.world_size = dist.get_world_size(group=group)
        self.device = torch.device("cuda", torch.cuda.current_device())
        self._stream: Optional[torch.cuda.Stream] = None
        self.dtype = dtype
        self.elem_size = 0
        self.max_numel = max_numel
        self.max_blocks = max_blocks
        self.profile = ""
        self.memop_supported = False
        self.profile_reason = ""
        self._tune_cache = tune_cache or default_cache_path(self.world_size)
        self._tuning_state: Optional[EnvelopeTuningState] = None

        error: Optional[str] = None
        if self.world_size not in _SUPPORTED_WORLD_SIZES:
            error = (
                f"world size {self.world_size} unsupported; "
                f"expected one of {_SUPPORTED_WORLD_SIZES}"
            )
        elif dtype not in _SUPPORTED_DTYPES:
            error = f"dtype {dtype} unsupported; expected one of {_SUPPORTED_DTYPES}"
        else:
            self.elem_size = torch.empty((), dtype=dtype).element_size()
            pack_elems = PACK_BYTES // self.elem_size
            if type(max_numel) is not int or max_numel <= 0 or max_numel % pack_elems != 0:
                error = (
                    f"max_numel must be a positive multiple of {pack_elems} "
                    f"for {dtype}, got {max_numel!r}"
                )
            elif type(max_blocks) is not int or max_blocks <= 0:
                error = f"max_blocks must be positive, got {max_blocks!r}"

        if error is None:
            try:
                if not isinstance(enable_pipeline, bool):
                    raise ValueError("enable_pipeline must be bool")
                if enable_codec is not None and not isinstance(enable_codec, bool):
                    raise ValueError("enable_codec must be bool")
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"

        self._joint_check(
            {
                "error": error,
                "max_numel": max_numel,
                "elem_size": self.elem_size,
                "max_blocks": max_blocks,
                "profile": profile,
                "tune_cache": self._tune_cache,
                "enable_pipeline": enable_pipeline,
                "enable_codec": enable_codec,
                "dtype": str(dtype),
            },
            "validating arguments",
        )

        try:
            decision = resolve_pcie_ipc_profile(group, requested=profile)
            self.ordered_4plus4 = decision.ordered_4plus4
            self.profile = decision.profile
            self.profile_reason = decision.reason
            module = get_pcie_ipc_comm_module()
            local_memop_supported = bool(module.memop_supported())
            nbytes = module.workspace_size(self.world_size, max_numel, self.elem_size, max_blocks)
        except Exception as exc:
            self._joint_check({"error": f"{type(exc).__name__}: {exc}"}, "preparing")
            raise

        prepared = self._joint_check(
            {"error": None, "memop_supported": local_memop_supported},
            "preparing",
            require_identical=False,
        )
        self.memop_supported = self.world_size in (4, 8) and all(
            entry["memop_supported"] for entry in prepared
        )

        self._ipc_ptrs = create_shared_buffer(nbytes, group=group)
        bind_error: Optional[str] = None
        try:
            self._handle = module.init(
                self._ipc_ptrs, self.rank, max_numel, self.elem_size, max_blocks
            )
            if self.memop_supported:
                module.set_memop_enabled(self._handle, True)
            torch.cuda.synchronize(self.device)
        except Exception as exc:
            bind_error = f"{type(exc).__name__}: {exc}"

        try:
            self._joint_check({"error": bind_error}, "binding the workspace")
        except Exception:
            self.destroy()
            raise

        try:
            if enable_pipeline and self.world_size == 4:
                self._pipeline = PipelineWorkspace(group, max_numel)
                self.pipeline_supported = True
                self.pipeline_signature = self._pipeline.signature
            if dtype == torch.bfloat16 and enable_codec is not False:
                self._codec = LosslessAllReduceWorkspace(group, max_numel)
                self.codec_supported = True
                self.codec_signature = self._codec.signature
                if self.world_size == 8:
                    self.codec_signature += ("island-v2-3bit" if self.ordered_4plus4 else "island-v1", self.ordered_4plus4)
            self._tuning_state = EnvelopeTuningState(
                AllReduceTuningAdapter(self),
                cache_path=self._tune_cache,
                tune_batches=tune_batches,
                warn_untuned=True,
            )
        except Exception:
            self.destroy()
            raise
        dist.barrier(group=group)

    def _joint_check(self, local: dict, what: str, *, require_identical: bool = True) -> List[dict]:
        return joint_check(
            self.group,
            self.world_size,
            local,
            what,
            collective_name="pcie ipc workspace",
            require_identical=require_identical,
        )

    @property
    def handle(self) -> int:
        if self._handle is None:
            raise RuntimeError("workspace has been destroyed")
        return self._handle

    @property
    def _tuned_configs_loaded(self) -> bool:
        return self._tuning_state is not None and self._tuning_state.covers_workspace()

    def _check_stream(self) -> None:
        self._stream = bind_stream(self.device, self._stream, "all_reduce")

    def rebind_stream(self) -> None:
        self._stream = None

    def launch_config(self, inp: torch.Tensor) -> Optional[IpcLaunchConfig]:
        if inp.device != self.device:
            raise ValueError(
                f"input is on {inp.device} but the workspace was built on {self.device}"
            )
        if self._handle is None:
            return None
        if inp.dtype not in _SUPPORTED_DTYPES:
            return None
        if inp.element_size() != self.elem_size:
            return None
        if not inp.is_contiguous() or inp.dim() == 0:
            return None
        numel = inp.numel()
        if numel > self.max_numel:
            return None
        return get_pcie_ipc_launch_config(self.world_size, numel, self.elem_size, self.max_blocks)

    def supports(self, inp: torch.Tensor) -> bool:
        return self.launch_config(inp) is not None

    def tuning_envelope(
        self,
        dtype: Optional[torch.dtype] = None,
        *,
        batch: Optional[int] = None,
        payload_bytes: Optional[int] = None,
    ) -> Optional[CompiledEnvelope]:
        """Return the active compiled payload envelope, or ``None`` if untuned."""
        if self._tuning_state is None:
            return None
        return self._tuning_state.tuning_envelope(
            dtype or self.dtype, batch=batch, payload_bytes=payload_bytes
        )

    def tuned_launch_config(self, inp: torch.Tensor) -> Optional[IpcLaunchConfig]:
        seed = self.launch_config(inp)
        if seed is None or self._tuning_state is None:
            return seed
        batch = inp.numel() // inp.shape[-1]
        return self._tuning_state.tuned_launch_config(inp, seed, batch=batch)

    def all_reduce(
        self,
        inp: torch.Tensor,
        *,
        out: Optional[torch.Tensor] = None,
        config: Optional[IpcLaunchConfig] = None,
        enable_pdl: bool = False,
    ) -> torch.Tensor:
        if self._handle is None:
            raise RuntimeError("workspace has been destroyed")
        if config is None:
            config = self.tuned_launch_config(inp)
            if config is None:
                raise ValueError(
                    f"unsupported shape {tuple(inp.shape)} dtype {inp.dtype} "
                    f"at {self.world_size} ranks; check supports() first"
                )
        elif self.launch_config(inp) is None:
            raise ValueError(
                f"unsupported shape {tuple(inp.shape)} dtype {inp.dtype} "
                f"at {self.world_size} ranks; check supports() first"
            )
        elif not isinstance(config, IpcLaunchConfig):
            raise TypeError("config must be an IpcLaunchConfig")
        if inp.device != self.device:
            raise ValueError(
                f"input is on {inp.device} but the workspace was built on {self.device}"
            )
        if out is None:
            out = torch.empty_like(inp)
        else:
            if out.device != self.device:
                raise ValueError(
                    f"output is on {out.device} but the workspace was built on {self.device}"
                )
            if out.dtype is not inp.dtype:
                raise ValueError(f"output dtype must be {inp.dtype}, got {out.dtype}")
            if tuple(out.shape) != tuple(inp.shape):
                raise ValueError(
                    f"output shape must be {tuple(inp.shape)}, got {tuple(out.shape)}"
                )
            if not out.is_contiguous():
                raise ValueError("output must be contiguous")
            in_begin = inp.data_ptr()
            in_end = in_begin + inp.numel() * inp.element_size()
            out_begin = out.data_ptr()
            out_end = out_begin + out.numel() * out.element_size()
            if max(in_begin, out_begin) < min(in_end, out_end):
                raise ValueError("input and output must not overlap or alias")
        self._check_stream()
        self._launch(inp, out, config, enable_pdl)
        return out

    def _launch(
        self,
        inp: torch.Tensor,
        out: torch.Tensor,
        config: IpcLaunchConfig,
        enable_pdl: bool = False,
    ) -> None:
        # AllReduce dispatch by IpcVariant ID (8 is reserved).
        #   0..3 -> raw SM kernels       4..6 -> raw CE ring, island, or ring with memops
        #   7    -> TP4 CE butterfly        9 -> BF16 codec with a schedule for each world size
        #   10..11 -> TP8 4+4 with a single or two-wave owner exchange
        #   12 -> same four-stage simultaneous schedule with the 3-bit encoder
        # SM kernels including 13 use blocks/threads as launch geometry. The CE codec uses them
        # as piece count and decode grid size. All ranks must select the same protocol
        # so that senders publish to the slots their peers poll.
        if config.variant == IpcVariant.LOSSLESS_PUSH:
            if self.world_size == 8 and not self.ordered_4plus4:
                raise ValueError("TP8 lossless push requires ordered 4+4 topology")
            if not self.codec_supported or inp.dtype != torch.bfloat16:
                raise ValueError("BF16 codec is not enabled for this input")
            if enable_pdl or not _is_launchable(
                self.world_size, config, self.max_blocks, inp.numel(), inp.element_size()
            ):
                raise ValueError("invalid lossless push configuration, shape or PDL request")
        if config.variant in _CODEC_VARIANTS:
            if config.variant in _ISLAND_CODEC_VARIANTS and not self.ordered_4plus4:
                raise ValueError("island AllReduce requires ordered TP8 4+4 topology")
            if self._codec is None or inp.dtype != torch.bfloat16:
                raise ValueError("BF16 codec is not enabled for this input")
            if enable_pdl or not _is_launchable(
                self.world_size, config, self.max_blocks, inp.numel(), inp.element_size()
            ):
                raise ValueError("invalid codec launch configuration, shape or PDL request")
            code = config.blocks + 128 * config.threads
            if config.variant == IpcVariant.LOSSLESS_CODEC:
                self._codec.launch(inp, out, code)
            elif config.variant == IpcVariant.LOSSLESS_ISLAND_3BIT:
                self._codec.launch_island_narrow(inp, out, code)
            else:
                stagger = config.variant == IpcVariant.LOSSLESS_ISLAND_STAGGERED
                self._codec.launch_island(inp, out, code, stagger)
            return
        if config.variant == IpcVariant.COPY_ENGINE_BUTTERFLY:
            if self._pipeline is None:
                raise ValueError("TP4 CE butterfly is not enabled for this workspace")
            if enable_pdl or not _is_launchable(
                self.world_size, config, self.max_blocks, inp.numel(), inp.element_size()
            ):
                raise ValueError("invalid pipeline launch configuration, shape or PDL request")
            self._pipeline.launch(inp, out, config.blocks)
            return
        get_pcie_ipc_comm_module().all_reduce(
            self.handle,
            inp,
            out,
            config.blocks,
            config.threads,
            int(config.variant),
            enable_pdl,
        )

    def prepare(
        self,
        shapes: Sequence[Tuple[int, int]],
        *,
        dtype: Optional[torch.dtype] = None,
    ) -> Dict[Tuple[int, int], Optional[IpcLaunchConfig]]:
        target_dtype = dtype or self.dtype
        norm_shapes = [(int(batch), int(hidden)) for batch, hidden in shapes]
        self._joint_check(
            {"error": None, "shapes": norm_shapes, "dtype": str(target_dtype)},
            "preparing launch configurations",
        )
        resolved: Dict[Tuple[int, int], Optional[IpcLaunchConfig]] = {}
        for batch, hidden in norm_shapes:
            probe = torch.empty((batch, hidden), dtype=target_dtype, device=self.device)
            resolved[(batch, hidden)] = self.tuned_launch_config(probe)
        return resolved

    def tune(
        self,
        hiddens: Optional[Sequence[int]] = None,
        *,
        min_bytes: Optional[int] = None,
        max_bytes: Optional[int] = None,
        dtype: Optional[torch.dtype] = None,
        cache: Optional[str] = None,
        tune_group=None,
        warmup: int = TUNE_WARMUP,
        repeat: int = TUNE_REPEAT,
        cudagraph_max_batch: Union[int, Literal["auto"]] = "auto",
    ):
        """Profile batches through the threshold with CUDA Graph replay, larger ones eagerly.

        The default uses eager for payloads >=64 MiB per rank or batches over 512.
        Set cudagraph_max_batch=0 for eager timing throughout. All ranks must agree.
        """
        assert self._tuning_state is not None
        return self._tuning_state.tune(
            hiddens,
            min_bytes=min_bytes,
            max_bytes=max_bytes,
            dtype=dtype or self.dtype,
            cache=cache,
            tune_group=tune_group,
            warmup=warmup,
            repeat=repeat,
            cudagraph_max_batch=cudagraph_max_batch,
        )

    def destroy(self) -> None:
        if self._codec is not None:
            self._codec.destroy()
            self._codec = None
        if self._pipeline is not None:
            self._pipeline.destroy()
            self._pipeline = None
        release_workspace(
            self,
            dispose=lambda handle: get_pcie_ipc_comm_module().dispose(handle),
            free=free_shared_buffer,
        )
        self._tuning_state = None

    def __enter__(self) -> "PcieIpcAllReduceWorkspace":
        return self

    def __exit__(self, *exc_info) -> None:
        self.destroy()
