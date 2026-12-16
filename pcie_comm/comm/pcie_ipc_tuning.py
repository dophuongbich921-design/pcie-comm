"""Candidate generation and 1D envelope adapter for PCIe IPC AllReduce."""

from __future__ import annotations

from functools import lru_cache
from typing import Optional, Sequence, Tuple

import torch
import torch.distributed as dist

from .pcie_ipc_policy import (
    CODEC_MAX_PIECES,
    MAX_BLOCKS,
    IpcLaunchConfig,
    IpcVariant,
    _BF16_VARIANTS,
    _CODEC_VARIANTS,
    _ISLAND_CODEC_VARIANTS,
    _is_launchable,
    get_pcie_ipc_launch_config,
)
from .pcie_ipc_topology import PROFILE_ROOTCPLX
from .runtime.constants import NARROW_CODEC_TUNE_MIN_BYTES, PACK_BYTES, TUNE_CODEC_GRIDS, TUNE_CODEC_PIECES
from .tuning import (
    TUNE_RANK_ROUNDS,
    TUNE_REPEAT,
    TUNE_SURVIVORS,
    TUNE_WARMUP,
    Tactic,
    _round_order,
    reduce_timings,
    reduce_verdict,
)
from .tuning_data import TUNING_DATA_VERSION, floating_initializer, reduction_matches

PCIE_IPC_TUNE_VERSION = 3
_PCIE_IPC_MEMOP_TUNE_VERSION = 5
_PCIE_IPC_PIPELINE_TUNE_VERSION = 5
_PCIE_IPC_PIPELINE_MEMOP_TUNE_VERSION = 7
_PCIE_IPC_TP4_PIPELINE_TUNE_VERSION = 14
_PCIE_IPC_TP4_PIPELINE_MEMOP_TUNE_VERSION = 15
_PCIE_IPC_STRIPED_TUNE_VERSION = 8
_PCIE_IPC_STRIPED_MEMOP_TUNE_VERSION = 9

TUNE_BLOCKS: Tuple[int, ...] = (1, 2, 4, 8, 12, 16, 32, 64, 96, 128)
TUNE_THREADS: Tuple[int, ...] = (64, 128, 256, 512, 1024)

TABLE_TACTIC = -1

CODEC_TUNING_VERSION = "bf16-push-v10"

PREFILL_SCREEN_BYTES = 4 * 1024 * 1024
PREFILL_MIN_THREADS = 256


def candidate_tactics(
    world_size: int,
    max_blocks: int = MAX_BLOCKS,
    blocks: Tuple[int, ...] = TUNE_BLOCKS,
    threads: Tuple[int, ...] = TUNE_THREADS,
    numel: Optional[int] = None,
    elem_size: int = 2,
    profile: Optional[str] = None,
    memop_supported: bool = False,
    pipeline_supported: bool = False,
    codec_supported: bool = False,
    ordered_4plus4: bool = False,
) -> Tuple[Tactic, ...]:
    """Return every launchable configuration worth profiling for this shape."""
    return _candidate_tactics_cached(
        world_size,
        max_blocks,
        blocks,
        threads,
        numel,
        elem_size,
        profile,
        memop_supported,
        pipeline_supported,
        codec_supported,
        ordered_4plus4,
    )


@lru_cache(maxsize=None)
def _candidate_tactics_cached(
    world_size,
    max_blocks,
    blocks,
    threads,
    numel,
    elem_size,
    profile,
    memop_supported,
    pipeline_supported,
    codec_supported,
    ordered_4plus4,
) -> Tuple[Tactic, ...]:
    screen = numel is not None and numel * elem_size >= PREFILL_SCREEN_BYTES
    out = []
    for variant in IpcVariant:
        if variant in _ISLAND_CODEC_VARIANTS and not ordered_4plus4:
            continue
        if variant == IpcVariant.LOSSLESS_ISLAND_3BIT and (
            numel is None or numel * elem_size < NARROW_CODEC_TUNE_MIN_BYTES
        ):
            continue
        if variant == IpcVariant.LOSSLESS_PUSH and (
            not codec_supported or (world_size == 8 and not ordered_4plus4)
        ):
            continue
        if variant in _CODEC_VARIANTS:
            if codec_supported and world_size in CODEC_MAX_PIECES:
                for pieces in TUNE_CODEC_PIECES:
                    for grid in TUNE_CODEC_GRIDS:
                        if _is_launchable(
                            world_size,
                            IpcLaunchConfig(pieces, grid, variant),
                            max_blocks,
                            numel,
                            elem_size,
                        ):
                            out.append((int(variant), pieces, grid))
            continue
        if variant == IpcVariant.COPY_ENGINE_BUTTERFLY and not pipeline_supported:
            continue
        if variant == IpcVariant.COPY_ENGINE_RING_MEMOP and not memop_supported:
            continue
        if (
            variant == IpcVariant.COPY_ENGINE_ISLAND
            and profile is not None
            and profile != PROFILE_ROOTCPLX
        ):
            continue
        for b in blocks:
            for t in threads:
                if screen and t < PREFILL_MIN_THREADS:
                    continue
                if _is_launchable(
                    world_size,
                    IpcLaunchConfig(b, t, variant),
                    max_blocks,
                    numel,
                    elem_size,
                ):
                    out.append((int(variant), b, t))
    return tuple(out)


def config_to_tactic(config: IpcLaunchConfig) -> Tactic:
    return (int(config.variant), int(config.blocks), int(config.threads))


def tactic_to_config(tactic: Sequence[int]) -> IpcLaunchConfig:
    if not isinstance(tactic, (tuple, list)) or len(tactic) != 3:
        raise ValueError(f"expected a 3-element tactic, got {tactic!r}")
    variant, blocks, threads = (int(v) for v in tactic)
    try:
        return IpcLaunchConfig(blocks, threads, IpcVariant(variant))
    except ValueError as exc:
        raise ValueError(f"tactic {tactic!r} names no variant: {exc}") from exc


def ar_divisor_bytes(world_size: int, config: IpcLaunchConfig, elem_size: int = 2) -> int:
    """Minimum payload byte alignment required for ``config``."""
    return PACK_BYTES


def resolve_tuned_config(
    table_config: IpcLaunchConfig,
    tactic,
    world_size: int,
    max_blocks: int,
) -> IpcLaunchConfig:
    """Decode ``tactic`` into a validated launch configuration, or fall back to ``table_config``."""
    if tactic is None or tactic == TABLE_TACTIC:
        return table_config
    try:
        config = tactic_to_config(tactic)
    except (TypeError, ValueError):
        return table_config
    if not _is_launchable(world_size, config, max_blocks):
        return table_config
    return config


def pack_config(config: IpcLaunchConfig) -> int:
    return (int(config.variant) << 32) | (int(config.blocks) << 16) | int(config.threads)


def _cache_key_head(
    world_size: int,
    profile: str,
    max_blocks: int,
    max_numel: int,
    memop_supported: bool = False,
    pipeline_supported: bool = False,
    pipeline_signature: Tuple = (),
    codec_supported: bool = False,
    codec_signature: Tuple = (),
) -> Tuple:
    version = _PCIE_IPC_MEMOP_TUNE_VERSION if memop_supported else PCIE_IPC_TUNE_VERSION
    if world_size in (4, 8):
        version = (
            _PCIE_IPC_STRIPED_MEMOP_TUNE_VERSION
            if memop_supported
            else _PCIE_IPC_STRIPED_TUNE_VERSION
        )
    if pipeline_supported:
        version = (
            _PCIE_IPC_PIPELINE_MEMOP_TUNE_VERSION
            if memop_supported
            else _PCIE_IPC_PIPELINE_TUNE_VERSION
        )
        if world_size == 4:
            version = (
                _PCIE_IPC_TP4_PIPELINE_MEMOP_TUNE_VERSION
                if memop_supported
                else _PCIE_IPC_TP4_PIPELINE_TUNE_VERSION
            )
    head = (
        version,
        int(world_size),
        str(profile),
        int(max_blocks),
        int(max_numel),
    )
    return (
        *head,
        *((True,) if memop_supported else ()),
        *((True, tuple(pipeline_signature)) if pipeline_supported else ()),
        TUNING_DATA_VERSION,
        CODEC_TUNING_VERSION if codec_supported else "no-codec",
        tuple(codec_signature) if codec_supported else (),
        "aligned-partitions-v1" if world_size == 2 else "staged-scratch-v2",
        False,  # historical FP16 codec opt-in field
    )


def cache_key_extras(
    world_size: int,
    profile: str,
    max_blocks: int,
    max_numel: int,
    dtype: torch.dtype,
    memop_supported: bool = False,
    pipeline_supported: bool = False,
    pipeline_signature: Tuple = (),
    codec_supported: bool = False,
    codec_signature: Tuple = (),
) -> Tuple:
    """Canonical workspace + dtype identity tuple for persisted envelopes."""
    return _cache_key_head(
        world_size,
        profile,
        max_blocks,
        max_numel,
        memop_supported,
        pipeline_supported,
        pipeline_signature,
        codec_supported,
        codec_signature,
    ) + (str(dtype),)


def default_cache_path(world_size: int) -> str:
    from ..jit.env import get_autotune_dir

    return str(get_autotune_dir() / f"pcie_ipc_all_reduce_ws{world_size}.json")


class AllReduceTuningAdapter:
    """Adapts ``PcieIpcAllReduceWorkspace`` to ``EnvelopeTuningState``."""

    collective_name = "PCIe IPC all-reduce"
    cache_stem = "pcie_ipc_all_reduce"
    base_divisor_bytes = PACK_BYTES

    def __init__(self, workspace) -> None:
        self._ws = workspace

    @property
    def group(self):
        return self._ws.group

    @property
    def rank(self) -> int:
        return self._ws.rank

    @property
    def world_size(self) -> int:
        return self._ws.world_size

    @property
    def device(self) -> torch.device:
        return self._ws.device

    @property
    def default_dtype(self) -> torch.dtype:
        return getattr(self._ws, "dtype", torch.bfloat16)

    @property
    def max_numel(self) -> int:
        return self._ws.max_numel

    def elem_size_for(self, dtype: torch.dtype) -> int:
        return torch.empty((), dtype=dtype).element_size()

    def max_divisor_bytes(self, dtype: torch.dtype) -> int:
        return PACK_BYTES

    def _codec_candidate(self, dtype: torch.dtype) -> bool:
        return getattr(self._ws, "codec_supported", False) and dtype == torch.bfloat16

    def workspace_cover_prefix(self) -> Tuple:
        ws = self._ws
        # Normalize nested tuples to lists on JSON round-trip via json.loads(json.dumps(...))
        import json

        raw = _cache_key_head(
            ws.world_size,
            ws.profile,
            ws.max_blocks,
            ws.max_numel,
            ws.memop_supported,
            getattr(ws, "pipeline_supported", False),
            getattr(ws, "pipeline_signature", ()),
            getattr(ws, "codec_supported", False),
            getattr(ws, "codec_signature", ()),
        )
        return tuple(json.loads(json.dumps(raw)))

    def workspace_signature(self, dtype: torch.dtype) -> Tuple:
        ws = self._ws
        return cache_key_extras(
            ws.world_size,
            ws.profile,
            ws.max_blocks,
            ws.max_numel,
            dtype,
            ws.memop_supported,
            getattr(ws, "pipeline_supported", False),
            getattr(ws, "pipeline_signature", ()),
            getattr(ws, "codec_supported", False),
            getattr(ws, "codec_signature", ()),
        )

    def characteristic_bytes(self, inp: torch.Tensor) -> int:
        return inp.numel() * inp.element_size()

    def shape_to_bytes(self, batch: int, hidden: int, dtype: torch.dtype) -> int:
        return batch * hidden * self.elem_size_for(dtype)

    def divisor_bytes(self, tactic: Tactic, elem_size: int) -> int:
        return ar_divisor_bytes(self._ws.world_size, tactic_to_config(tactic), elem_size)

    def seed_tactic(self, payload_bytes: int, dtype: torch.dtype) -> Optional[Tactic]:
        elem_size = self.elem_size_for(dtype)
        if payload_bytes <= 0 or payload_bytes % elem_size != 0:
            return None
        numel = payload_bytes // elem_size
        if numel > self._ws.max_numel:
            return None
        if hasattr(self._ws, "launch_config"):
            probe = torch.empty((1, numel), dtype=dtype, device=self._ws.device)
            cfg = self._ws.launch_config(probe)
        else:
            cfg = get_pcie_ipc_launch_config(
                self._ws.world_size, numel, elem_size, self._ws.max_blocks
            )
        return None if cfg is None else config_to_tactic(cfg)

    def candidate_tactics(self, payload_bytes: int, dtype: torch.dtype) -> Tuple[Tactic, ...]:
        elem_size = self.elem_size_for(dtype)
        numel = payload_bytes // elem_size
        ws = self._ws
        return candidate_tactics(
            ws.world_size,
            ws.max_blocks,
            numel=numel,
            elem_size=elem_size,
            profile=ws.profile,
            memop_supported=ws.memop_supported,
            pipeline_supported=getattr(ws, "pipeline_supported", False),
            codec_supported=self._codec_candidate(dtype),
            ordered_4plus4=getattr(ws, "ordered_4plus4", False),
        )

    def is_launchable(self, tactic: Tactic, payload_bytes: int, dtype: torch.dtype) -> bool:
        elem_size = self.elem_size_for(dtype)
        if payload_bytes <= 0 or payload_bytes % elem_size != 0:
            return False
        try:
            config = tactic_to_config(tactic)
        except (TypeError, ValueError):
            return False
        ws = self._ws
        if config.variant == IpcVariant.COPY_ENGINE_BUTTERFLY and not getattr(
            ws, "pipeline_supported", False
        ):
            return False
        if config.variant == IpcVariant.LOSSLESS_ISLAND_3BIT and payload_bytes < NARROW_CODEC_TUNE_MIN_BYTES:
            return False
        if config.variant in _ISLAND_CODEC_VARIANTS and not getattr(ws, "ordered_4plus4", False):
            return False
        if config.variant in _BF16_VARIANTS and not self._codec_candidate(dtype):
            return False
        if (
            config.variant == IpcVariant.LOSSLESS_PUSH
            and ws.world_size == 8
            and not getattr(ws, "ordered_4plus4", False)
        ):
            return False
        if config.variant == IpcVariant.COPY_ENGINE_RING_MEMOP and not getattr(
            ws, "memop_supported", False
        ):
            return False
        return _is_launchable(
            ws.world_size,
            config,
            ws.max_blocks,
            payload_bytes // elem_size,
            elem_size,
        )

    def tactic_to_config(self, tactic: Tactic) -> IpcLaunchConfig:
        return tactic_to_config(tactic)

    def config_to_tactic(self, config: IpcLaunchConfig) -> Tactic:
        return config_to_tactic(config)

    def make_buffers(self, payload_bytes: int, dtype: torch.dtype):
        elem_size = self.elem_size_for(dtype)
        numel = payload_bytes // elem_size
        inp = floating_initializer((1, numel), dtype, self._ws.device)
        out = torch.empty_like(inp)
        ref = inp.float().clone()
        abs_sum = ref.abs()
        if self._ws.group is not None or dist.is_initialized():
            dist.all_reduce(ref, group=self._ws.group)
            dist.all_reduce(abs_sum, group=self._ws.group)
        return inp, out, ref, abs_sum

    def check_correct(
        self,
        out: torch.Tensor,
        reference: torch.Tensor,
        absolute_sum: Optional[torch.Tensor],
    ) -> bool:
        return bool(reduction_matches(out, reference, absolute_sum, self._ws.world_size))

    def launch(self, inp: torch.Tensor, out: torch.Tensor, tactic: Tactic) -> None:
        self._ws._launch(inp, out, tactic_to_config(tactic))

    def rebind_stream(self) -> None:
        self._ws.rebind_stream()

    def joint_check(self, local: dict, what: str) -> None:
        self._ws._joint_check(local, what)


__all__ = [
    "AllReduceTuningAdapter",
    "CODEC_TUNING_VERSION",
    "PCIE_IPC_TUNE_VERSION",
    "PREFILL_MIN_THREADS",
    "PREFILL_SCREEN_BYTES",
    "TABLE_TACTIC",
    "TUNE_BLOCKS",
    "TUNE_CODEC_GRIDS",
    "TUNE_CODEC_PIECES",
    "TUNE_RANK_ROUNDS",
    "TUNE_REPEAT",
    "TUNE_SURVIVORS",
    "TUNE_THREADS",
    "TUNE_WARMUP",
    "_round_order",
    "ar_divisor_bytes",
    "cache_key_extras",
    "candidate_tactics",
    "config_to_tactic",
    "default_cache_path",
    "floating_initializer",
    "pack_config",
    "reduce_timings",
    "reduce_verdict",
    "resolve_tuned_config",
    "tactic_to_config",
]
