"""Standalone PCIe IPC collectives with locally maintained CUDA implementations."""

from .version import __version__
from .autotuner import AutoTuner, autotune
from .comm import (
    PcieIpcAllReduceWorkspace,
    PcieIpcAllGatherWorkspace,
    PcieIpcReduceScatterWorkspace,
    LosslessAllGatherWorkspace,
    LosslessAllReduceWorkspace,
)

__all__ = [
    "AutoTuner",
    "autotune",
    "PcieIpcAllReduceWorkspace",
    "PcieIpcAllGatherWorkspace",
    "PcieIpcReduceScatterWorkspace",
    "LosslessAllGatherWorkspace",
    "LosslessAllReduceWorkspace",
]
