"""Capability and cache boundaries of the newly integrated data planes."""

from types import SimpleNamespace

import pytest
import torch

from pcie_comm.comm import IpcLaunchConfig, IpcVariant
from pcie_comm.comm.pcie_ipc_policy import _is_launchable
from pcie_comm.comm.pcie_ipc_tuning import (
    AllReduceTuningAdapter,
    cache_key_extras,
    candidate_tactics,
)


def test_pipeline_candidates_require_collectively_prepared_backend():
    world, variant = 4, IpcVariant.COPY_ENGINE_BUTTERFLY
    inactive = candidate_tactics(world, numel=8 * 1024 * 1024)
    active = candidate_tactics(world, numel=8 * 1024 * 1024, pipeline_supported=True)
    assert not any(t[0] in (7, 8) for t in inactive)
    new = {t for t in active if t[0] in (7, 8)}
    assert new == {(int(variant), 1, 256), (int(variant), 2, 256)}
    assert all(
        _is_launchable(world, IpcLaunchConfig(t[1], t[2], IpcVariant(t[0])), 128, 8 * 1024 * 1024)
        for t in new
    )


def test_pipeline_shape_and_depth_filter_prevents_partial_collective():
    world, variant = 4, IpcVariant.COPY_ENGINE_BUTTERFLY
    n = world * 8 * 3 + 8
    candidates = candidate_tactics(world, numel=n, pipeline_supported=True)
    assert (int(variant), 1, 256) in candidates
    assert (int(variant), 2, 256) in candidates
    assert _is_launchable(world, IpcLaunchConfig(2, 256, variant), 128, n)
    assert not _is_launchable(world, IpcLaunchConfig(2, 256, variant), 128, n + 1)
    assert not _is_launchable(world, IpcLaunchConfig(1, 256, variant), 128, 0)
    assert not _is_launchable(2, IpcLaunchConfig(1, 256, variant), 128, n)


def test_retired_pipeline_tactic_cannot_dispatch():
    ws = SimpleNamespace(world_size=8, max_blocks=128, pipeline_supported=True)
    assert not AllReduceTuningAdapter(ws).is_launchable((8, 1, 256), 4096, torch.bfloat16)


@pytest.mark.parametrize("memop,version", [(False, 12), (True, 13)])
def test_tp4_transport_change_invalidates_old_pipeline_tuning_only(memop, version):
    args = (4, "single-switch", 128, 8 * 1024 * 1024, torch.bfloat16)
    fallback = cache_key_extras(*args, memop_supported=memop, pipeline_supported=True)
    ipc = cache_key_extras(
        *args,
        memop_supported=memop,
        pipeline_supported=True,
        pipeline_signature=("ce-ipc-v2", ("gpu0", "gpu1", "gpu2", "gpu3")),
    )
    reordered = cache_key_extras(
        *args,
        memop_supported=memop,
        pipeline_supported=True,
        pipeline_signature=("ce-ipc-v2", ("gpu0", "gpu2", "gpu1", "gpu3")),
    )
    assert fallback[0] == ipc[0] == version
    assert ipc != fallback
    assert ipc != reordered
    assert cache_key_extras(*args, memop_supported=memop)[0] == (5 if memop else 3)
    assert cache_key_extras(8, *args[1:], memop_supported=memop, pipeline_supported=True)[0] == (
        7 if memop else 5
    )
