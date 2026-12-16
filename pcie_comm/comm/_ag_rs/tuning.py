"""Unified 1D shard-byte envelope tuning adapter for AllGather and ReduceScatter."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Callable, Dict, Generic, List, Optional, Protocol, Sequence, Tuple, TypeVar

import torch
import torch.distributed as dist

from ..runtime.constants import (
    AG_RS_MAX_BLOCKS,
    AG_RS_MAX_THREADS,
    NARROW_CODEC_TUNE_MIN_BYTES,
    PACK_BYTES,
    TUNE_CODEC_GRIDS,
    TUNE_CODEC_PIECES,
)
from ..tuning import (
    TUNE_REPEAT as PCIE_IPC_TUNE_REPEAT,
    TUNE_WARMUP as PCIE_IPC_TUNE_WARMUP,
    CompiledEnvelope,
    EnvelopeTuningState,
    Tactic,
)
from ..tuning.state import LARGE_EAGER_BYTES
from ..tuning_data import TUNING_DATA_VERSION, floating_initializer, reduction_matches

PCIE_IPC_TUNE_BLOCKS: Tuple[int, ...] = (
    1,
    2,
    3,
    4,
    6,
    8,
    12,
    16,
    24,
    32,
    48,
    AG_RS_MAX_BLOCKS,
)
PCIE_IPC_TUNE_THREADS: Tuple[int, ...] = (64, 128, 256, AG_RS_MAX_THREADS)
PCIE_IPC_TUNE_BATCHES: Tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)


class _Config(Protocol):
    @property
    def blocks(self) -> int: ...

    @property
    def threads(self) -> int: ...

    @property
    def variant(self) -> IntEnum: ...


_ConfigT = TypeVar("_ConfigT", bound=_Config)
_VariantT = TypeVar("_VariantT", bound=IntEnum)


@dataclass(frozen=True)
class PcieIpcCollectiveTuningSpec(Generic[_ConfigT, _VariantT]):
    cache_stem: str
    version: int
    config_type: Callable[[int, int, _VariantT], _ConfigT]
    variant_type: type[_VariantT]
    grid_variants: Tuple[_VariantT, ...]
    fixed_configs: Tuple[_ConfigT, ...]
    is_launchable: Callable[[int, _ConfigT, int, bool], bool]
    reduction: bool = False
    codec_variants: Tuple[_VariantT, ...] = ()
    large_codec_variants: Tuple[_VariantT, ...] = ()


def default_cache_path(
    spec: PcieIpcCollectiveTuningSpec[_ConfigT, _VariantT],
    world_size: int,
    dtype: torch.dtype,
    placement_fingerprint: str,
) -> str:
    from ...jit.env import get_autotune_dir

    dtype_name = str(dtype).removeprefix("torch.")
    placement = placement_fingerprint or "unknown"
    filename = f"{spec.cache_stem}_ws{world_size}_{dtype_name}_{placement}.json"
    return str(get_autotune_dir() / filename)


def config_to_tactic(config: _Config) -> Tactic:
    return int(config.variant), int(config.blocks), int(config.threads)


def tactic_to_config(
    spec: PcieIpcCollectiveTuningSpec[_ConfigT, _VariantT], tactic: Sequence[int]
) -> _ConfigT:
    if not isinstance(tactic, (list, tuple)) or len(tactic) != 3:
        raise ValueError(f"expected a three-element tactic, got {tactic!r}")
    variant, blocks, threads = (int(value) for value in tactic)
    return spec.config_type(blocks, threads, spec.variant_type(variant))


def candidate_configs(
    spec: PcieIpcCollectiveTuningSpec[_ConfigT, _VariantT],
    *,
    world_size: int,
    shard_numel: int,
    element_size: int,
    max_blocks: int,
    ordered_4plus4: bool = False,
    codec_supported: bool = False,
    blocks: Tuple[int, ...] = PCIE_IPC_TUNE_BLOCKS,
    threads: Tuple[int, ...] = PCIE_IPC_TUNE_THREADS,
) -> Tuple[_ConfigT, ...]:
    """Enumerate useful, launchable configurations in deterministic order."""
    payload_bytes = shard_numel * element_size
    if (
        shard_numel <= 0
        or element_size <= 0
        or PACK_BYTES % element_size != 0
        or payload_bytes % PACK_BYTES != 0
    ):
        return ()

    shard_packs = payload_bytes // PACK_BYTES
    configs: List[_ConfigT] = []
    for variant in spec.grid_variants:
        if variant in spec.codec_variants and not (codec_supported and element_size == 2):
            continue
        for block_count in blocks:
            for thread_count in threads:
                useful_blocks = (shard_packs + thread_count - 1) // thread_count
                if block_count > useful_blocks:
                    continue
                config = spec.config_type(block_count, thread_count, variant)
                if spec.is_launchable(world_size, config, max_blocks, ordered_4plus4):
                    configs.append(config)
    configs.extend(
        config
        for config in spec.fixed_configs
        if spec.is_launchable(world_size, config, max_blocks, ordered_4plus4)
    )
    if codec_supported and element_size == 2:
        for variant in spec.codec_variants:
            if variant in spec.grid_variants:
                continue
            if variant in spec.large_codec_variants and payload_bytes < NARROW_CODEC_TUNE_MIN_BYTES:
                continue
            for pieces in TUNE_CODEC_PIECES:
                for grid in TUNE_CODEC_GRIDS:
                    config = spec.config_type(pieces, grid, variant)
                    if spec.is_launchable(world_size, config, max_blocks, ordered_4plus4):
                        configs.append(config)
    return tuple(dict.fromkeys(configs))


class CollectiveEnvelopeAdapter(Generic[_ConfigT, _VariantT]):
    """Adapts an AG or RS workspace + spec to ``EnvelopeTuningState``."""

    base_divisor_bytes = PACK_BYTES

    def __init__(
        self,
        workspace,
        spec: PcieIpcCollectiveTuningSpec[_ConfigT, _VariantT],
    ) -> None:
        self._ws = workspace
        self._spec = spec

    @property
    def collective_name(self) -> str:
        return self._spec.cache_stem

    @property
    def cache_stem(self) -> str:
        return self._spec.cache_stem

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
        return self._ws.dtype

    @property
    def max_numel(self) -> int:
        return self._ws.max_numel

    def elem_size_for(self, dtype: torch.dtype) -> int:
        return self._ws.element_size

    def max_divisor_bytes(self, dtype: torch.dtype) -> int:
        return PACK_BYTES

    def workspace_signature(self, dtype: torch.dtype) -> Tuple:
        ws = self._ws
        signature = (
            self._spec.version,
            self._spec.cache_stem,
            ws.world_size,
            ws.ordered_4plus4,
            ws.placement_fingerprint,
            ws.max_blocks,
            ws.max_numel,
            str(dtype),
            TUNING_DATA_VERSION,
        )
        if self._spec.codec_variants:
            signature += (self._codec_enabled(dtype),)
        return signature

    def _codec_enabled(self, dtype: torch.dtype) -> bool:
        return dtype == torch.bfloat16 and getattr(self._ws, "codec_supported", False)

    def workspace_cover_prefix(self) -> Tuple:
        return self.workspace_signature(self._ws.dtype)

    def characteristic_bytes(self, inp: torch.Tensor) -> int:
        return self._ws._tuning_shard_numel(inp) * self._ws.element_size

    def shape_to_bytes(self, batch: int, hidden: int, dtype: torch.dtype) -> int:
        return batch * hidden * self._ws.element_size

    def divisor_bytes(self, tactic: Tactic, elem_size: int) -> int:
        return PACK_BYTES

    def seed_tactic(self, payload_bytes: int, dtype: torch.dtype) -> Optional[Tactic]:
        ws = self._ws
        if payload_bytes <= 0 or payload_bytes % PACK_BYTES != 0:
            return None
        shard_numel = payload_bytes // ws.element_size
        if shard_numel <= 0 or shard_numel > ws.max_numel:
            return None
        probe_shape = ws._tuning_input_shape(1, shard_numel)
        probe = torch.empty(probe_shape, dtype=ws.dtype, device=ws.device)
        seed = ws.launch_config(probe)
        return None if seed is None else config_to_tactic(seed)

    def candidate_tactics(self, payload_bytes: int, dtype: torch.dtype) -> Tuple[Tactic, ...]:
        if payload_bytes % PACK_BYTES:
            return ()
        ws = self._ws
        shard_numel = payload_bytes // ws.element_size
        configs = candidate_configs(
            self._spec,
            world_size=ws.world_size,
            shard_numel=shard_numel,
            element_size=ws.element_size,
            max_blocks=ws.max_blocks,
            ordered_4plus4=ws.ordered_4plus4,
            codec_supported=self._codec_enabled(dtype),
        )
        return tuple(config_to_tactic(c) for c in configs)

    def is_launchable(self, tactic: Tactic, payload_bytes: int, dtype: torch.dtype) -> bool:
        if payload_bytes <= 0 or payload_bytes % PACK_BYTES != 0:
            return False
        try:
            config = tactic_to_config(self._spec, tactic)
        except (TypeError, ValueError):
            return False
        ws = self._ws
        if config.variant in self._spec.large_codec_variants and payload_bytes < NARROW_CODEC_TUNE_MIN_BYTES:
            return False
        if config.variant in self._spec.codec_variants and not self._codec_enabled(dtype):
            return False
        return self._spec.is_launchable(ws.world_size, config, ws.max_blocks, ws.ordered_4plus4)

    def tactic_to_config(self, tactic: Tactic) -> _ConfigT:
        return tactic_to_config(self._spec, tactic)

    def config_to_tactic(self, config: _ConfigT) -> Tactic:
        return config_to_tactic(config)

    def make_buffers(self, payload_bytes: int, dtype: torch.dtype):
        ws = self._ws
        shard_numel = payload_bytes // ws.element_size
        in_shape = ws._tuning_input_shape(1, shard_numel)
        inp = floating_initializer(in_shape, ws.dtype, ws.device)
        out_shape = ws._tuning_output_shape(inp)
        out = torch.empty(out_shape, dtype=ws.dtype, device=ws.device)
        ref_dtype = torch.float32 if self._spec.reduction else ws.dtype
        ref = torch.empty(out_shape, dtype=ref_dtype, device=ws.device)
        ref_inp = inp.float() if self._spec.reduction else inp
        ws._tuning_reference(ref_inp, ref)
        abs_sum = None
        if self._spec.reduction:
            abs_sum = torch.empty_like(ref)
            ws._tuning_reference(ref_inp.abs(), abs_sum)
        return inp, out, ref, abs_sum

    def check_correct(
        self,
        out: torch.Tensor,
        reference: torch.Tensor,
        absolute_sum: Optional[torch.Tensor],
    ) -> bool:
        if self._spec.reduction:
            return bool(reduction_matches(out, reference, absolute_sum, self._ws.world_size))
        return torch.equal(out.view(torch.uint8), reference.view(torch.uint8))

    def launch(self, inp: torch.Tensor, out: torch.Tensor, tactic: Tactic) -> None:
        self._ws._launch(inp, out, tactic_to_config(self._spec, tactic))

    def rebind_stream(self) -> None:
        self._ws.rebind_stream()

    def joint_check(self, local: dict, what: str) -> None:
        self._ws._joint_check(local, what)


class PcieIpcCollectiveTuningState(Generic[_ConfigT, _VariantT]):
    """Shard-byte lower-envelope tuning state shared by AllGather and ReduceScatter."""

    def __init__(
        self,
        workspace,
        spec: PcieIpcCollectiveTuningSpec[_ConfigT, _VariantT],
        *,
        tune_batches: Optional[Sequence[int]] = None,
        tune_cache: Optional[str] = None,
        tune_mode: str = "graph",
    ) -> None:
        self.workspace = workspace
        self.spec = spec
        cache_path = tune_cache or default_cache_path(
            spec,
            workspace.world_size,
            workspace.dtype,
            workspace.placement_fingerprint,
        )
        modes = {"graph": None, "eager": 0, "auto": LARGE_EAGER_BYTES}
        workspace._joint_check(
            {
                "tune_mode": tune_mode,
                "error": (
                    None
                    if isinstance(tune_mode, str) and tune_mode in modes
                    else "tune_mode must be 'auto', 'graph' or 'eager'"
                ),
            },
            "validating the timing mode",
        )
        self.adapter = CollectiveEnvelopeAdapter(workspace, spec)
        self._state = EnvelopeTuningState(
            self.adapter,
            cache_path=cache_path,
            tune_batches=tune_batches,
            warn_untuned=False,
            eager_from_bytes=modes[tune_mode],
        )
        self.tune_batches = self._state.tune_batches
        self.cache_path = self._state.cache_path

    def tuning_envelope(self, *, payload_bytes: Optional[int] = None) -> Optional[CompiledEnvelope]:
        return self._state.tuning_envelope(self.workspace.dtype, payload_bytes=payload_bytes)

    def tuned_launch_config(self, inp: torch.Tensor) -> Optional[_ConfigT]:
        seed = self.workspace.launch_config(inp)
        return self._state.tuned_launch_config(inp, seed)

    def prepare(
        self, shapes: Sequence[Tuple[int, int]]
    ) -> Dict[Tuple[int, int], Optional[_ConfigT]]:
        norm_shapes = [(int(batch), int(hidden)) for batch, hidden in shapes]
        self.workspace._joint_check(
            {"error": None, "shapes": norm_shapes, "dtype": str(self.workspace.dtype)},
            "preparing launch configurations",
        )
        resolved: Dict[Tuple[int, int], Optional[_ConfigT]] = {}
        for batch, hidden in norm_shapes:
            in_shape = self.workspace._tuning_input_shape(batch, hidden)
            probe = torch.empty(in_shape, dtype=self.workspace.dtype, device=self.workspace.device)
            resolved[(batch, hidden)] = self.tuned_launch_config(probe)
        return resolved

    def tune(
        self,
        hiddens: Optional[Sequence[int]] = None,
        *,
        min_bytes: Optional[int] = None,
        max_bytes: Optional[int] = None,
        cache: Optional[str] = None,
        tune_group=None,
        warmup: int = PCIE_IPC_TUNE_WARMUP,
        repeat: int = PCIE_IPC_TUNE_REPEAT,
    ):
        return self._state.tune(
            hiddens,
            min_bytes=min_bytes,
            max_bytes=max_bytes,
            dtype=self.workspace.dtype,
            cache=cache,
            tune_group=tune_group,
            warmup=warmup,
            repeat=repeat,
        )
