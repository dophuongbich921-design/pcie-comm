"""Standalone PCIe IPC collectives with locally maintained CUDA implementations."""

from .version import __version__
from .comm import (
    PcieIpcAllReduceWorkspace,
    PcieIpcAllGatherWorkspace,
    PcieIpcReduceScatterWorkspace,
    LosslessAllGatherWorkspace,
    LosslessAllReduceWorkspace,
)

__all__ = [
    "PcieIpcAllReduceWorkspace",
    "PcieIpcAllGatherWorkspace",
    "PcieIpcReduceScatterWorkspace",
    "LosslessAllGatherWorkspace",
    "LosslessAllReduceWorkspace",
]
