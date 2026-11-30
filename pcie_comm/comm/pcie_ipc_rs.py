"""Workspace and autotuned dispatch for SUM PCIe IPC ReduceScatter."""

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
from .pcie_ipc_rs_policy import (
    PcieIpcReduceScatterLaunchConfig,
    PcieIpcReduceScatterVariant,
    _is_launchable,
    get_pcie_ipc_reduce_scatter_launch_config,
)
from .tuning import CompiledEnvelope

_TUNING_SPEC = PcieIpcCollectiveTuningSpec(
    cache_stem="pcie_ipc_reduce_scatter",
    version=6,
    config_type=PcieIpcReduceScatterLaunchConfig,
    variant_type=PcieIpcReduceScatterVariant,
    grid_variants=tuple(PcieIpcReduceScatterVariant),
    fixed_configs=(),
    reduction=True,
    is_launchable=_is_launchable,
)


class PcieIpcReduceScatterWorkspace(_PcieIpcWorkspace):
    """Workspace for SUM reduce-scatter over PCIe IPC.

    ``max_numel`` is the largest rank-local **output** shard. Input has shape
    ``[world_size * local_rows, hidden]`` and each rank receives the reduced
    shard at its rank-major offset with shape ``[local_rows, hidden]``.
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
        tune_mode: str = "graph",
    ) -> None:
        super().__init__(
            group=group,
            max_numel=max_numel,
            dtype=dtype,
            max_blocks=max_blocks,
            collective_name="PCIe IPC reduce-scatter",
            module_getter=get_pcie_ipc_ag_rs_module,
            workspace_size_name="reduce_scatter_workspace_size",
            init_name="reduce_scatter_init",
            dispose_name="reduce_scatter_dispose",
        )
        try:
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

    def launch_config(self, inp: torch.Tensor) -> Optional[PcieIpcReduceScatterLaunchConfig]:
        if not self._supports_input(inp):
            return None
        if inp.shape[0] % self.world_size != 0:
            return None
        shard_numel = inp.numel() // self.world_size
        if shard_numel > self.max_numel:
            return None
        return get_pcie_ipc_reduce_scatter_launch_config(
            self.world_size,
            shard_numel,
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

    def tuned_launch_config(self, inp: torch.Tensor) -> Optional[PcieIpcReduceScatterLaunchConfig]:
        return self._tuning_state.tuned_launch_config(inp)

    def prepare(
        self, shapes: Sequence[Tuple[int, int]]
    ) -> Dict[Tuple[int, int], Optional[PcieIpcReduceScatterLaunchConfig]]:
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

    def reduce_scatter(
        self,
        inp: torch.Tensor,
        *,
        out: Optional[torch.Tensor] = None,
        config: Optional[PcieIpcReduceScatterLaunchConfig] = None,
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
        elif not isinstance(config, PcieIpcReduceScatterLaunchConfig):
            raise TypeError("config must be a PcieIpcReduceScatterLaunchConfig")
        elif not _is_launchable(
            self.world_size,
            config,
            self.max_blocks,
            self.ordered_4plus4,
        ):
            raise ValueError(f"config {config} is not launchable for this workspace")

        expected_shape = (inp.shape[0] // self.world_size, inp.shape[1])
        if out is None:
            out = torch.empty(expected_shape, dtype=inp.dtype, device=inp.device)
        else:
            self._validate_output(out, expected_shape)
        self._validate_no_overlap(inp, out)

        self._check_stream("reduce_scatter")
        self._launch(inp, out, config)
        return out

    def _launch(
        self,
        inp: torch.Tensor,
        out: torch.Tensor,
        config: PcieIpcReduceScatterLaunchConfig,
    ) -> None:
        get_pcie_ipc_ag_rs_module().reduce_scatter(
            self.handle,
            inp,
            out,
            config.blocks,
            config.threads,
            int(config.variant),
        )

    def _tuning_input_shape(self, batch: int, hidden: int) -> Tuple[int, int]:
        return batch * self.world_size, hidden

    def _tuning_shard_numel(self, inp: torch.Tensor) -> int:
        return inp.numel() // self.world_size

    def _tuning_output_shape(self, inp: torch.Tensor) -> Tuple[int, int]:
        return inp.shape[0] // self.world_size, inp.shape[1]

    def _tuning_reference(self, inp: torch.Tensor, out: torch.Tensor) -> None:
        if self.group is not None or dist.is_initialized():
            dist.reduce_scatter_tensor(out, inp, op=dist.ReduceOp.SUM, group=self.group)
        else:
            shard = inp.shape[0] // self.world_size
            out.copy_(inp.view(self.world_size, shard, inp.shape[1]).sum(0))


__all__ = [
    "PcieIpcReduceScatterLaunchConfig",
    "PcieIpcReduceScatterVariant",
    "PcieIpcReduceScatterWorkspace",
]
