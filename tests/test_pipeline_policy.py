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


@pytest.mark.parametrize("world,ordered", [(2, False), (4, False), (8, False), (8, True)])
@pytest.mark.parametrize("enabled", [False, True])
def test_lossless_push_uses_rank_local_bf16_tiles(world, ordered, enabled):
    workspace = SimpleNamespace(
        world_size=world,
        max_blocks=16,
        ordered_4plus4=ordered,
        codec_supported=enabled,
        profile="single-switch",
        memop_supported=False,
    )
    adapter = AllReduceTuningAdapter(workspace)
    variant = IpcVariant.LOSSLESS_PUSH
    assert int(variant) == 13
    tactic = (int(variant), 12, 256)
    allowed = enabled and (world == 4 or (world == 8 and ordered))
    for size in (262144, 1048592):
        assert (tactic in adapter.candidate_tactics(size, torch.bfloat16)) == allowed
        assert adapter.is_launchable(tactic, size, torch.bfloat16) == allowed
        assert not adapter.is_launchable(tactic, size, torch.float16)
    for size in (16, 262143, 262145):
        assert not adapter.is_launchable(tactic, size, torch.bfloat16)
    for blocks, threads in ((True, 256), (32, 256), (1, 63), (1, 1056)):
        assert not _is_launchable(world, IpcLaunchConfig(blocks, threads, variant), 16, 524288)


@pytest.mark.parametrize("world", [4, 8])
@pytest.mark.parametrize("memop", [False, True])
def test_striped_owner_tuning_does_not_load_contiguous_timings(world, memop):
    args = ("single-switch", 128, 8 * 1024 * 1024, torch.bfloat16)
    key = cache_key_extras(world, *args, memop_supported=memop)
    assert key[0] == (9 if memop else 8)
    assert cache_key_extras(2, *args, memop_supported=memop)[0] == (5 if memop else 3)


def test_tp8_lossless_push_full_cta_avoids_legacy_wave_cache():
    shape = 2 * 1024 * 1024
    config = IpcLaunchConfig(4, 1024, IpcVariant.LOSSLESS_PUSH)
    assert _is_launchable(8, config, 16, shape, 2)
    key = cache_key_extras(8, "single-switch", 16, shape, torch.bfloat16, codec_supported=True)
    assert "bf16-push-v10" in key


def test_lossless_push_preserves_native_grid_and_checks_topology(monkeypatch):
    from pcie_comm.comm import pcie_ipc_ar

    calls = []
    module = SimpleNamespace(all_reduce=lambda *args: calls.append(args))
    monkeypatch.setattr(pcie_ipc_ar, "get_pcie_ipc_comm_module", lambda: module)
    workspace = object.__new__(pcie_ipc_ar.PcieIpcAllReduceWorkspace)
    workspace._handle = 42
    workspace.world_size, workspace.max_blocks = 8, 16
    workspace.ordered_4plus4 = workspace.codec_supported = True
    source = torch.empty(131072, dtype=torch.bfloat16)
    output = torch.empty_like(source)
    config = IpcLaunchConfig(8, 512, IpcVariant.LOSSLESS_PUSH)
    workspace._launch(source, output, config)
    assert calls == [(42, source, output, 8, 512, 13, False)]
    with pytest.raises(ValueError, match="PDL"):
        workspace._launch(source, output, config, enable_pdl=True)
    workspace.ordered_4plus4 = False
    with pytest.raises(ValueError, match="topology"):
        workspace._launch(source, output, config)
    workspace.ordered_4plus4 = True
    workspace.codec_supported = False
    with pytest.raises(ValueError, match="BF16"):
        workspace._launch(source, output, config)
    assert len(calls) == 1


@pytest.mark.parametrize("memop,version", [(False, 14), (True, 15)])
def test_tp4_striped_owner_invalidates_pipeline_tuning(memop, version):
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
    assert cache_key_extras(*args, memop_supported=memop)[0] == (9 if memop else 8)
    assert cache_key_extras(8, *args[1:], memop_supported=memop, pipeline_supported=True)[0] == (
        7 if memop else 5
    )
