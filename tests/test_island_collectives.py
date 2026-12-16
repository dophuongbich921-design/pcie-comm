import pytest
from pcie_comm.comm.pcie_ipc_policy import IpcVariant
from pcie_comm.comm.pcie_ipc_tuning import candidate_tactics
from pcie_comm.comm.pcie_ipc_ag_policy import (
    PcieIpcAllGatherLaunchConfig,
    PcieIpcAllGatherVariant,
    _is_launchable,
)


@pytest.mark.parametrize("world,ordered", [(2, False), (4, False), (8, False), (8, True)])
def test_raw_gather_push_admission_and_cached_dispatch(world, ordered):
    import torch
    from types import SimpleNamespace

    from pcie_comm.comm._ag_rs.tuning import CollectiveEnvelopeAdapter
    from pcie_comm.comm.pcie_ipc_ag import _TUNING_SPEC

    workspace = SimpleNamespace(
        world_size=world,
        max_blocks=8,
        element_size=2,
        ordered_4plus4=ordered,
        codec_supported=False,
    )
    adapter = CollectiveEnvelopeAdapter(workspace, _TUNING_SPEC)
    tactics = adapter.candidate_tactics(8192, torch.bfloat16)
    assert int(PcieIpcAllGatherVariant.ISLAND_PUSH) == 9
    for variant, allowed in (
        (PcieIpcAllGatherVariant.FLAT_PUSH, world in (4, 8)),
        (PcieIpcAllGatherVariant.ISLAND_PUSH, world == 8 and ordered),
    ):
        tactic = (int(variant), 2, 128)
        assert (tactic in tactics) == allowed
        assert adapter.is_launchable(tactic, 8192, torch.bfloat16) == allowed
        assert not _is_launchable(
            world, PcieIpcAllGatherLaunchConfig(True, 128, variant), 8, ordered
        )


@pytest.mark.parametrize(
    "world,ordered,allowed",
    [(2, False, False), (4, True, False), (8, False, False), (8, True, True)],
)
def test_island_variants_require_ordered_tp8(world, ordered, allowed):
    ar = {int(IpcVariant.LOSSLESS_ISLAND), int(IpcVariant.LOSSLESS_ISLAND_STAGGERED)}
    for codec in (False, True):
        candidates = candidate_tactics(
            world, numel=524296, codec_supported=codec, ordered_4plus4=ordered
        )
        assert {t[0] for t in candidates} & ar == (ar if allowed and codec else set())
    for kind in (
        PcieIpcAllGatherVariant.LOSSLESS_RELAY_ONE,
        PcieIpcAllGatherVariant.LOSSLESS_RELAY_TWO,
        PcieIpcAllGatherVariant.LOSSLESS_ROTATING_RING,
    ):
        config = PcieIpcAllGatherLaunchConfig(2, 64, kind)
        assert _is_launchable(world, config, 64, ordered) == allowed


def _check_ar_replay(world, rank, port, cache):
    import torch
    import torch.distributed as dist
    from pcie_comm import PcieIpcAllReduceWorkspace
    from pcie_comm.comm import IpcLaunchConfig

    torch.cuda.set_device(rank)
    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world
    )
    n = 65536 + 8
    try:
        with PcieIpcAllReduceWorkspace(dist.group.WORLD, n, tune_cache=cache) as ws:
            if not ws.ordered_4plus4:
                return
            configs = [
                IpcLaunchConfig(1, 64, IpcVariant.LOSSLESS_CODEC),
                IpcLaunchConfig(4, 32, IpcVariant.LOSSLESS_ISLAND_STAGGERED),
                IpcLaunchConfig(2, 64, IpcVariant.LOSSLESS_ISLAND),
            ]
            x = torch.empty((1, n), dtype=torch.bfloat16, device="cuda")
            outputs = [torch.empty_like(x) for _ in configs]
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for config, y in zip(configs, outputs):
                    ws.all_reduce(x, out=y, config=config)
            for iteration in range(12):
                gen = torch.Generator().manual_seed(507 + iteration)
                parts = torch.randn(8, 1, n, generator=gen).bfloat16()
                x.copy_(parts[rank])
                if rank == iteration % 8:
                    torch.cuda._sleep(100000)
                graph.replay()
                xor = parts[:4] + parts[4:]
                old = (xor[0] + xor[2]) + (xor[1] + xor[3])
                halves = (parts[::4] + parts[2::4]) + (parts[1::4] + parts[3::4])
                island = halves[0] + halves[1]
                for result, reference in zip(outputs, (old, island, island)):
                    assert torch.equal(result.cpu(), reference)
            graph.reset()
    finally:
        dist.destroy_process_group()


@pytest.mark.gpu
def test_tp8_replay_switches_reduction_tree(tmp_path):
    import torch
    from tests.helpers import multi_process_parallel

    if torch.cuda.device_count() < 8 or not all(
        torch.cuda.can_device_access_peer(i, j) for i in range(8) for j in range(8) if i != j
    ):
        pytest.skip("requires eight peer-accessible GPUs")
    multi_process_parallel(8, _check_ar_replay, args=(str(tmp_path / "ar.json"),))


@pytest.mark.parametrize("world,ordered,codec", [(2, False, True), (4, True, True), (8, False, True), (8, True, False), (8, True, True)])
@pytest.mark.parametrize("numel", [(64 << 19) - 8, 64 << 19])
def test_three_bit_tuning_admission(world, ordered, codec, numel):
    from pcie_comm.comm._ag_rs.tuning import candidate_configs
    from pcie_comm.comm.pcie_ipc_ag import _TUNING_SPEC

    wanted = world == 8 and ordered and codec and 2 * numel >= 64 << 20
    ar = candidate_tactics(world, numel=numel, ordered_4plus4=ordered, codec_supported=codec)
    assert ((int(IpcVariant.LOSSLESS_ISLAND_3BIT), 2, 128) in ar) == wanted
    ag = candidate_configs(_TUNING_SPEC, world_size=world, shard_numel=numel, element_size=2,
                           max_blocks=64, ordered_4plus4=ordered, codec_supported=codec)
    cfg = PcieIpcAllGatherLaunchConfig(2, 128, PcieIpcAllGatherVariant.LOSSLESS_ROTATING_RING_3BIT)
    assert (cfg in ag) == wanted


def test_three_bit_explicit_small_dispatch_routes_to_the_narrow_entry_points():
    import torch
    from pcie_comm import PcieIpcAllReduceWorkspace, PcieIpcAllGatherWorkspace
    from pcie_comm.comm.pcie_ipc_policy import IpcLaunchConfig
    from pcie_comm.comm.pcie_ipc_lossless import LosslessAllReduceWorkspace, _TunableLosslessAllGatherWorkspace

    inp = torch.empty((1, 264), dtype=torch.bfloat16)
    code = 2 + 128 * 64
    calls = []
    for cls, backend, cfg, fn in (
        (PcieIpcAllReduceWorkspace, LosslessAllReduceWorkspace,
         IpcLaunchConfig(2, 64, IpcVariant.LOSSLESS_ISLAND_3BIT), "island_reduce_narrow"),
        (PcieIpcAllGatherWorkspace, _TunableLosslessAllGatherWorkspace,
         PcieIpcAllGatherLaunchConfig(2, 64, PcieIpcAllGatherVariant.LOSSLESS_ROTATING_RING_3BIT),
         "rotating_ring_gather_narrow"),
    ):
        ws = object.__new__(cls)
        ws._codec = object.__new__(backend)
        ws._codec._launch_named = lambda name, x, y, config: calls.append((name, config))
        if cls is PcieIpcAllReduceWorkspace:
            ws.world_size, ws.max_blocks, ws.ordered_4plus4 = 8, 64, True
        ws._launch(inp, inp.clone(), cfg)
        assert calls[-1] == (fn, code)
