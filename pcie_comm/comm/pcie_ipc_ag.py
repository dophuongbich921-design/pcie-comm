"""Workspace and autotuned dispatch for out-of-place PCIe IPC AllGather."""

from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from ._ag_rs.module import get_pcie_ipc_ag_rs_module
from ._ag_rs.tuning import (
    PCIE_IPC_TUNE_REPEAT,
    PCIE_IPC_TUNE_WARMUP,
    PcieIpcCollectiveTuningSpec,
    PcieIpcCollectiveTuningState,
)
from ._ag_rs.workspace import PCIE_IPC_MAX_BLOCKS, _PcieIpcWorkspace
from .pcie_ipc_ag_policy import (
    PcieIpcAllGatherLaunchConfig,
    PcieIpcAllGatherVariant,
    _BF16_VARIANTS,
    _CODEC_VARIANTS,
    _RELAY_VARIANTS,
    _is_launchable,
    get_pcie_ipc_all_gather_launch_config,
)
from .pcie_ipc_lossless import _TunableLosslessAllGatherWorkspace
from .tuning import CompiledEnvelope

_TUNING_SPEC = PcieIpcCollectiveTuningSpec(
    cache_stem="pcie_ipc_all_gather",
    version=16,
    config_type=PcieIpcAllGatherLaunchConfig,
    variant_type=PcieIpcAllGatherVariant,
    grid_variants=(
        PcieIpcAllGatherVariant.FLAT_PUSH,
        PcieIpcAllGatherVariant.RECURSIVE_DOUBLING,
        PcieIpcAllGatherVariant.ISLAND_PUSH,
        PcieIpcAllGatherVariant.LOSSLESS_PUSH,
    ),
    fixed_configs=(PcieIpcAllGatherLaunchConfig(1, 32, PcieIpcAllGatherVariant.COPY_ENGINE),),
    is_launchable=_is_launchable,
    codec_variants=_BF16_VARIANTS,
    large_codec_variants=(PcieIpcAllGatherVariant.LOSSLESS_ROTATING_RING_3BIT,),
)


class PcieIpcAllGatherWorkspace(_PcieIpcWorkspace):
    """Workspace for out-of-place PCIe IPC all-gather.

    ``max_numel`` is the largest rank-local **input** shard, not the gathered
    output size. Input has shape ``[local_rows, hidden]`` and output is
    rank-major with shape ``[world_size * local_rows, hidden]``.
    BF16 tuning compares raw transport, SM tile push and CE codecs, including
    relay and rotating-ring schedules on ordered TP8.
    Set ``enable_codec=False`` to omit the shared codec slab.
    ``tune_mode="eager"`` times direct launches, including host submission, and
    loads eager-measured tactics. ``"graph"`` measures CUDA Graph replay.
    ``"auto"`` measures shards below 64 MiB with graphs and larger shards eagerly.
    """

    def __init__(
        self,
        group: ProcessGroup,
        max_numel: int,
        dtype: torch.dtype = torch.bfloat16,
        max_blocks: int = PCIE_IPC_MAX_BLOCKS,
        tune_batches: Optional[Sequence[int]] = None,
        tune_cache: Optional[str] = None,
        *,
        enable_codec: Optional[bool] = None,
        tune_mode: str = "auto",
    ) -> None:
        self._codec = None
        super().__init__(
            group=group,
            max_numel=max_numel,
            dtype=dtype,
            max_blocks=max_blocks,
            collective_name="PCIe IPC all-gather",
            module_getter=get_pcie_ipc_ag_rs_module,
            workspace_size_name="all_gather_workspace_size",
            init_name="all_gather_init",
            dispose_name="all_gather_dispose",
            has_copy_engine=True,
        )
        try:
            valid_option = enable_codec is None or isinstance(enable_codec, bool)
            self._joint_check(
                {
                    "error": None if valid_option else "enable_codec must be bool or None",
                    "enable_codec": enable_codec,
                },
                "configuring AllGather codec",
            )
            if dtype == torch.bfloat16 and enable_codec is not False:
                self._codec = _TunableLosslessAllGatherWorkspace(group, max_numel)
            self._tuning_state = PcieIpcCollectiveTuningState(
                self,
                _TUNING_SPEC,
                tune_batches=tune_batches,
                tune_cache=tune_cache,
                tune_mode=tune_mode,
            )
        except Exception:
            self.destroy()
            raise

    @property
    def codec_supported(self) -> bool:
        return self._codec is not None

    def destroy(self) -> None:
        if self._codec is not None:
            self._codec.destroy()
            self._codec = None
        super().destroy()

    def launch_config(self, inp: torch.Tensor) -> Optional[PcieIpcAllGatherLaunchConfig]:
        if not self._supports_input(inp):
            return None
        if inp.numel() > self.max_numel:
            return None
        return get_pcie_ipc_all_gather_launch_config(
            self.world_size,
            inp.numel(),
            self.max_blocks,
            self.element_size,
            self.ordered_4plus4,
        )

    def supports(self, inp: torch.Tensor) -> bool:
        return self.launch_config(inp) is not None

    def tuning_envelope(self, *, payload_bytes: Optional[int] = None) -> Optional[CompiledEnvelope]:
        """Return the timing envelope for a rank-local shard size.

        With no size, prefer the graph envelope if both modes are populated.
        """
        return self._tuning_state.tuning_envelope(payload_bytes=payload_bytes)

    def tuned_launch_config(self, inp: torch.Tensor) -> Optional[PcieIpcAllGatherLaunchConfig]:
        return self._tuning_state.tuned_launch_config(inp)

    def prepare(
        self, shapes: Sequence[Tuple[int, int]]
    ) -> Dict[Tuple[int, int], Optional[PcieIpcAllGatherLaunchConfig]]:
        return self._tuning_state.prepare(shapes)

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
        return self._tuning_state.tune(
            hiddens,
            min_bytes=min_bytes,
            max_bytes=max_bytes,
            cache=cache,
            tune_group=tune_group,
            warmup=warmup,
            repeat=repeat,
        )

    def all_gather(
        self,
        inp: torch.Tensor,
        *,
        out: Optional[torch.Tensor] = None,
        config: Optional[PcieIpcAllGatherLaunchConfig] = None,
    ) -> torch.Tensor:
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
        elif not isinstance(config, PcieIpcAllGatherLaunchConfig):
            raise TypeError("config must be a PcieIpcAllGatherLaunchConfig")
        elif config.variant in _BF16_VARIANTS and not self.codec_supported:
            raise ValueError("BF16 AllGather codec is not enabled for this workspace")
        elif not _is_launchable(
            self.world_size,
            config,
            self.max_blocks,
            self.ordered_4plus4,
        ):
            raise ValueError(f"config {config} is not launchable for this workspace")

        expected_shape = (inp.shape[0] * self.world_size, inp.shape[1])
        if out is None:
            out = torch.empty(expected_shape, dtype=inp.dtype, device=inp.device)
        else:
            self._validate_output(out, expected_shape)
        self._validate_no_overlap(inp, out)

        self._check_stream("all_gather")
        self._launch(inp, out, config)
        return out

    def _launch(
        self,
        inp: torch.Tensor,
        out: torch.Tensor,
        config: PcieIpcAllGatherLaunchConfig,
    ) -> None:
        # All transports produce output in source-rank order.
        #   0..2, 9 -> raw bytes (SM push, SM recursive doubling, or CE)
        #   3    -> compressed CE ring      -> decode into out[owner]
        #   4    -> compressed CE doubling  -> decode into out[owner]
        #   5..6 -> compressed island relay with one or two bridge pairs
        #   7    -> one rotating cross-island sender per island
        #   8    -> same rotating edge schedule with the 3-bit encoder
        # All compressed CE schedules share the ring-sized workspace. The low seven bits
        # of code hold the piece count. The remaining bits hold the decode grid size.
        if config.variant in _CODEC_VARIANTS:
            assert self._codec is not None
            code = config.blocks + 128 * config.threads
            if config.variant == PcieIpcAllGatherVariant.LOSSLESS_RING:
                self._codec.launch_ring(inp, out, code)
            elif config.variant == PcieIpcAllGatherVariant.LOSSLESS_ROTATING_RING:
                self._codec.launch_rotating_ring(inp, out, code)
            elif config.variant == PcieIpcAllGatherVariant.LOSSLESS_ROTATING_RING_3BIT:
                self._codec.launch_rotating_ring_narrow(inp, out, code)
            elif config.variant in _RELAY_VARIANTS:
                two = config.variant == PcieIpcAllGatherVariant.LOSSLESS_RELAY_TWO
                self._codec.launch_relay(inp, out, code, two)
            else:
                self._codec.launch(inp, out, code)
            return
        get_pcie_ipc_ag_rs_module().all_gather(
            self.handle,
            inp,
            out,
            config.blocks,
            config.threads,
            int(config.variant),
        )

    def _tuning_input_shape(self, batch: int, hidden: int) -> Tuple[int, int]:
        return batch, hidden

    def _tuning_shard_numel(self, inp: torch.Tensor) -> int:
        return inp.numel()

    def _tuning_output_shape(self, inp: torch.Tensor) -> Tuple[int, int]:
        return inp.shape[0] * self.world_size, inp.shape[1]

    def _tuning_reference(self, inp: torch.Tensor, out: torch.Tensor) -> None:
        if self.group is not None or dist.is_initialized():
            dist.all_gather_into_tensor(out, inp, group=self.group)
        else:
            out.copy_(inp.repeat(self.world_size, 1))


__all__ = [
    "PcieIpcAllGatherLaunchConfig",
    "PcieIpcAllGatherVariant",
    "PcieIpcAllGatherWorkspace",
]
