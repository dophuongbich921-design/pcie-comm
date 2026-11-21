"""Capability and cache boundaries of the newly integrated data planes."""

from types import SimpleNamespace

import pytest
import torch

from pcie_comm.comm import IpcLaunchConfig, IpcVariant, RdmaRingConfig
from pcie_comm.comm.pcie_ipc_policy import _is_launchable
from pcie_comm.comm.pcie_ipc_tuning import (
    AllReduceTuningAdapter,
    cache_key_extras,
    candidate_tactics,
)


@pytest.mark.parametrize(
    "world,variant", [(4, IpcVariant.COPY_ENGINE_BUTTERFLY), (8, IpcVariant.COPY_ENGINE_RDMA_RING)]
)
def test_pipeline_candidates_require_collectively_prepared_backend(world, variant):
    inactive = candidate_tactics(world, numel=8 * 1024 * 1024)
    active = candidate_tactics(world, numel=8 * 1024 * 1024, pipeline_supported=True)
    assert not any(t[0] in (7, 8) for t in inactive)
    new = {t for t in active if t[0] in (7, 8)}
    assert new == {(int(variant), 1, 256), (int(variant), 2, 256)}
    assert all(
        _is_launchable(world, IpcLaunchConfig(t[1], t[2], IpcVariant(t[0])), 128, 8 * 1024 * 1024)
        for t in new
    )


@pytest.mark.parametrize(
    "world,variant", [(4, IpcVariant.COPY_ENGINE_BUTTERFLY), (8, IpcVariant.COPY_ENGINE_RDMA_RING)]
)
def test_pipeline_shape_and_depth_filter_prevents_partial_collective(world, variant):
    n = world * 8 * 3
    candidates = candidate_tactics(world, numel=n, pipeline_supported=True)
    assert (int(variant), 1, 256) in candidates
    assert (int(variant), 2, 256) not in candidates
    assert not _is_launchable(world, IpcLaunchConfig(2, 256, variant), 128, n)
    assert not _is_launchable(world, IpcLaunchConfig(1, 256, variant), 128, 0)
    assert not _is_launchable(2, IpcLaunchConfig(1, 256, variant), 128, n)


def test_pipeline_cache_cannot_hit_legacy_or_other_rdma_path():
    args = (8, "rootcplx-noswitch", 128, 8 * 1024 * 1024, torch.bfloat16)
    legacy = cache_key_extras(*args)
    no_nic = cache_key_extras(*args, pipeline_supported=True)
    nic_a = cache_key_extras(
        *args, pipeline_supported=True, rdma_signature=(("mlx5_0", "mlx5_1"), (50, 54))
    )
    nic_b = cache_key_extras(
        *args, pipeline_supported=True, rdma_signature=(("mlx5_0", "mlx5_1"), (0, 32))
    )
    assert len({legacy, no_nic, nic_a, nic_b}) == 4
    assert legacy[0] == 3 and nic_a[0] == 5
    ws = SimpleNamespace(
        world_size=args[0],
        profile=args[1],
        max_blocks=args[2],
        max_numel=args[3],
        memop_supported=False,
        pipeline_supported=True,
        rdma_signature=(("mlx5_0", "mlx5_1"), (50, 54)),
    )
    adapter = AllReduceTuningAdapter(ws)
    assert adapter.workspace_signature(torch.bfloat16) == nic_a


def test_rdma_configuration_rejects_incomplete_pair_before_collective_binding():
    RdmaRingConfig(("mlx5_0", "mlx5_1"), proxy_cpus=(50, 54)).validate()
    for config in [
        RdmaRingConfig(("mlx5_0",)),
        RdmaRingConfig(("mlx5_0", "mlx5_1"), ports=(0, 1)),
        RdmaRingConfig(("mlx5_0", "mlx5_1"), proxy_cpus=(-2, 54)),
    ]:
        with pytest.raises(ValueError):
            config.validate()


@pytest.mark.parametrize("memop,version", [(False, 9), (True, 10)])
def test_tp4_transport_change_invalidates_old_pipeline_tuning_only(memop, version):
    args = (4, "single-switch", 128, 8 * 1024 * 1024, torch.bfloat16)
    fallback = cache_key_extras(*args, memop_supported=memop, pipeline_supported=True)
    ipc = cache_key_extras(
        *args,
        memop_supported=memop,
        pipeline_supported=True,
        rdma_signature=("ce-ipc-v1", ("gpu0", "gpu1", "gpu2", "gpu3")),
    )
    reordered = cache_key_extras(
        *args,
        memop_supported=memop,
        pipeline_supported=True,
        rdma_signature=("ce-ipc-v1", ("gpu0", "gpu2", "gpu1", "gpu3")),
    )
    assert fallback[0] == ipc[0] == version
    assert ipc != fallback
    assert ipc != reordered
    assert cache_key_extras(*args, memop_supported=memop)[0] == (4 if memop else 3)
    assert cache_key_extras(8, *args[1:], memop_supported=memop, pipeline_supported=True)[0] == (
        6 if memop else 5
    )
