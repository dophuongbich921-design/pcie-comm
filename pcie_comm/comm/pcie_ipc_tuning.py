"""Candidate generation and 1D envelope adapter for PCIe IPC AllReduce."""

from __future__ import annotations

from functools import lru_cache
import os
import pathlib
from typing import Optional, Sequence, Tuple

import torch
import torch.distributed as dist

from .pcie_ipc_policy import (
    CODEC_MAX_PIECES,
    MAX_BLOCKS,
    IpcLaunchConfig,
    IpcVariant,
    _is_launchable,
    get_pcie_ipc_launch_config,
)
from .pcie_ipc_topology import PROFILE_ROOTCPLX
from .runtime.constants import PACK_BYTES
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
_PCIE_IPC_MEMOP_TUNE_VERSION = 4
_PCIE_IPC_PIPELINE_TUNE_VERSION = 5
_PCIE_IPC_PIPELINE_MEMOP_TUNE_VERSION = 6
_PCIE_IPC_TP4_PIPELINE_TUNE_VERSION = 9
_PCIE_IPC_TP4_PIPELINE_MEMOP_TUNE_VERSION = 10

TUNE_BLOCKS: Tuple[int, ...] = (1, 2, 4, 8, 12, 16, 32, 64, 96, 128)
TUNE_THREADS: Tuple[int, ...] = (64, 128, 256, 512, 1024)

TABLE_TACTIC = -1

CODEC_TUNING_VERSION = "lossless-v2-stage-payload"
TUNE_CODEC_PIECES = (1, 2, 4, 8, 16, 32, 64)
TUNE_CODEC_GRIDS = (32, 64, 128, 256)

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
) -> Tuple[Tactic, ...]:
    screen = numel is not None and numel * elem_size >= PREFILL_SCREEN_BYTES
    out = []
    for variant in IpcVariant:
        if variant == IpcVariant.LOSSLESS_CODEC:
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
        if variant in (IpcVariant.COPY_ENGINE_BUTTERFLY, IpcVariant.COPY_ENGINE_RDMA_RING):
            if not pipeline_supported:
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
            if variant == IpcVariant.COPY_ENGINE_RING_MEMOP and b != 1:
                continue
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
    if config.variant == IpcVariant.LOSSLESS_CODEC:
        factor = 1 if world_size == 2 else world_size
        return factor * config.blocks * 256 * elem_size
    if config.variant in (
        IpcVariant.COPY_ENGINE_BUTTERFLY,
        IpcVariant.COPY_ENGINE_RDMA_RING,
        IpcVariant.COPY_ENGINE_RING,
        IpcVariant.COPY_ENGINE_RING_MEMOP,
    ):
        return world_size * config.blocks * PACK_BYTES
    if config.variant == IpcVariant.COPY_ENGINE_ISLAND:
        return 4 * config.blocks * PACK_BYTES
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
    rdma_signature: Tuple = (),
    codec_supported: bool = False,
    codec_signature: Tuple = (),
) -> Tuple:
    version = _PCIE_IPC_MEMOP_TUNE_VERSION if memop_supported else PCIE_IPC_TUNE_VERSION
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
    if memop_supported:
        head += (True,)
    if pipeline_supported:
        head += (True, list(rdma_signature) if isinstance(rdma_signature, tuple) else rdma_signature)
    return (
        *head[:5],
        *((True,) if memop_supported else ()),
        *((True, tuple(rdma_signature)) if pipeline_supported else ()),
        TUNING_DATA_VERSION,
        CODEC_TUNING_VERSION if codec_supported else "no-codec",
        tuple(codec_signature) if codec_supported else (),
    )


def cache_key_extras(
    world_size: int,
    profile: str,
    max_blocks: int,
    max_numel: int,
    dtype: torch.dtype,
    memop_supported: bool = False,
    pipeline_supported: bool = False,
    rdma_signature: Tuple = (),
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
        rdma_signature,
        codec_supported,
        codec_signature,
    ) + (str(dtype),)


def default_cache_path(world_size: int) -> str:
    override = os.getenv("PCIE_COMM_AUTOTUNE_DIR")
    if override:
        base = pathlib.Path(override)
    else:
        from ..jit.env import PCIE_COMM_WORKSPACE_DIR

        base = PCIE_COMM_WORKSPACE_DIR / "autotune"
    return str(base / f"pcie_ipc_all_reduce_ws{world_size}.json")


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
        elem_size = self.elem_size_for(dtype)
        ws = self._ws
        if getattr(ws, "codec_supported", False) and ws.world_size in CODEC_MAX_PIECES:
            factor = 1 if ws.world_size == 2 else ws.world_size
            return factor * CODEC_MAX_PIECES[ws.world_size] * 256 * elem_size
        return ws.world_size * 4 * PACK_BYTES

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
            getattr(ws, "rdma_signature", ()),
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
            getattr(ws, "rdma_signature", ()),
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
            codec_supported=getattr(ws, "codec_supported", False),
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
        if config.variant in (
            IpcVariant.COPY_ENGINE_BUTTERFLY,
            IpcVariant.COPY_ENGINE_RDMA_RING,
        ) and not getattr(ws, "pipeline_supported", False):
            return False
        if config.variant == IpcVariant.LOSSLESS_CODEC and not getattr(
            ws, "codec_supported", False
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
