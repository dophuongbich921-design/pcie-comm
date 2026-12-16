from types import SimpleNamespace

import pytest
import torch

from pcie_comm import LosslessAllGatherWorkspace
from pcie_comm.comm import pcie_ipc_ag as ag, pcie_ipc_lossless
from pcie_comm.comm._ag_rs.tuning import CollectiveEnvelopeAdapter, PcieIpcCollectiveTuningState


def test_lossless_all_gather_output_and_overlap(monkeypatch):
    ws = object.__new__(LosslessAllGatherWorkspace)
    ws._handle, ws._bound_stream = 1, None
    ws.world_size = 4
    ws.device, ws.max_numel = torch.device("cpu"), 264
    monkeypatch.setattr(pcie_ipc_lossless, "bind_stream", lambda *args: None)
    launches = []
    ws.module = SimpleNamespace(pipeline_all_gather=lambda *args: launches.append(args))

    storage = torch.empty(5 * 264, dtype=torch.bfloat16)
    # Input starts inside a proposed output, beyond its first rank's slice.
    inp = storage[3 * 264 : 4 * 264].view(33, 8)
    assert not ws.supports(inp.half())
    assert ws.supports(inp)
    with pytest.raises(ValueError, match="overlap"):
        ws.all_gather(inp, storage[: 4 * 264].view(132, 8))
    with pytest.raises(ValueError, match="shape"):
        ws.all_gather(inp, torch.empty_like(inp))
    assert not launches

    out = ws.all_gather(inp, pieces=2, grid=32)
    assert out.shape == (132, 8) and out.dtype == inp.dtype
    handle, source, dest, config = launches.pop()
    assert handle == 1 and source is inp and dest is out and config == 2 + 128 * 32
    assert ws.supports(inp.flatten()[:8])
    assert not ws.supports(inp.flatten()[:-1])


@pytest.mark.parametrize(
    "winner",
    [
        "COPY_ENGINE",
        "FLAT_PUSH",
        "ISLAND_PUSH",
        "LOSSLESS_PUSH",
        "LOSSLESS_RING",
        "LOSSLESS_RECURSIVE_DOUBLING",
        "LOSSLESS_RELAY_ONE",
        "LOSSLESS_RELAY_TWO",
        "LOSSLESS_ROTATING_RING",
    ],
)
def test_plain_gather_dispatches_measured_winner_after_reload(tmp_path, monkeypatch, winner):
    from pcie_comm.comm.tuning import profiler

    ws = object.__new__(ag.PcieIpcAllGatherWorkspace)
    ws._world_size, ws._rank, ws._group = 8, 0, None
    ws._max_blocks, ws._max_numel = 1, 520
    ws._handle, ws._device = 1, torch.device("cpu")
    ws._dtype, ws._element_size = torch.bfloat16, 2
    ws._placement_fingerprint, ws._ordered_4plus4 = "test", True
    ws._joint_check = lambda *args, **kwargs: None
    ws._check_stream = lambda *args: None
    variant = ag.PcieIpcAllGatherVariant
    calls = []

    def copy(inp, out, name):
        calls.append(name)
        out.copy_(inp.repeat(8, 1))

    ws._codec = SimpleNamespace(
        launch=lambda inp, out, code: copy(inp, out, "LOSSLESS_RECURSIVE_DOUBLING"),
        launch_rotating_ring=lambda inp, out, code: copy(inp, out, "LOSSLESS_ROTATING_RING"),
        launch_ring=lambda inp, out, code: copy(inp, out, "LOSSLESS_RING"),
        launch_relay=lambda inp, out, code, two: copy(
            inp, out, "LOSSLESS_RELAY_TWO" if two else "LOSSLESS_RELAY_ONE"
        ),
    )
    raw = SimpleNamespace(
        all_gather=lambda handle, inp, out, blocks, threads, v: copy(inp, out, variant(v).name)
    )
    monkeypatch.setattr(ag, "get_pcie_ipc_ag_rs_module", lambda: raw)

    def timing(adapter, inp, out, tactic, *args):
        return 100 if variant(tactic[0]).name == winner else 900

    monkeypatch.setattr(profiler, "_time_tactic_ns", timing)
    path = str(tmp_path / "ag.json")

    def reload():
        ws._tuning_state = PcieIpcCollectiveTuningState(ws, ag._TUNING_SPEC, tune_cache=path)

    reload()
    ws.tune(min_bytes=1040, max_bytes=1040, warmup=1, repeat=2)
    assert {"COPY_ENGINE", "LOSSLESS_RING", "LOSSLESS_RECURSIVE_DOUBLING"} <= set(calls)
    reload()
    x = torch.ones(1, 520, dtype=ws.dtype)
    out = ws.all_gather(x)
    assert calls[-1] == winner
    assert torch.equal(out, x.repeat(8, 1))

    ws._codec = None
    reload()
    assert ws.tuning_envelope() is None
    assert ws.tuned_launch_config(x) == ws.launch_config(x)
    with pytest.raises(ValueError, match="codec"):
        ws.all_gather(x, config=ag.PcieIpcAllGatherLaunchConfig(2, 64, variant.LOSSLESS_RING))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("codec_supported", [True, False])
def test_gather_tuner_filters_codec_candidates_and_cache_hits(dtype, codec_supported):
    ws = SimpleNamespace(
        world_size=8, max_blocks=1, element_size=dtype.itemsize,
        ordered_4plus4=False, codec_supported=codec_supported,
    )
    adapter = CollectiveEnvelopeAdapter(ws, ag._TUNING_SPEC)
    enabled = codec_supported and dtype == torch.bfloat16
    tactics = adapter.candidate_tactics(1040, dtype)
    assert not adapter.candidate_tactics(1041, dtype)
    for variant in (
        ag.PcieIpcAllGatherVariant.LOSSLESS_RING,
        ag.PcieIpcAllGatherVariant.LOSSLESS_RECURSIVE_DOUBLING,
    ):
        tactic = (int(variant), 2, 64)
        assert (tactic in tactics) == enabled
        assert adapter.is_launchable(tactic, 1040, dtype) == enabled
        for pieces, grid in [(3, 64), (8, 64), (2, 3), (2, 2049)]:
            assert not adapter.is_launchable((int(variant), pieces, grid), 1040, dtype)
    assert (int(ag.PcieIpcAllGatherVariant.COPY_ENGINE), 1, 32) in tactics


@pytest.mark.parametrize("world,ordered", [(2, False), (4, False), (8, False), (8, True)])
@pytest.mark.parametrize(
    "dtype,enabled", [(torch.bfloat16, True), (torch.bfloat16, False), (torch.float16, True)]
)
def test_lossless_push_uses_sm_grid_and_bf16_admission(world, ordered, dtype, enabled):
    workspace = SimpleNamespace(
        world_size=world,
        max_blocks=8,
        element_size=2,
        ordered_4plus4=ordered,
        codec_supported=enabled,
    )
    adapter = CollectiveEnvelopeAdapter(workspace, ag._TUNING_SPEC)
    variant = int(ag.PcieIpcAllGatherVariant.LOSSLESS_PUSH)
    assert variant == 10
    assert ag._TUNING_SPEC.version == 16
    allowed = enabled and dtype == torch.bfloat16 and (world == 4 or (world == 8 and ordered))
    tactic = (variant, 3, 256)
    assert (tactic in adapter.candidate_tactics(65536, dtype)) == allowed
    assert adapter.is_launchable(tactic, 65536, dtype) == allowed
    for blocks, threads in ((16, 64), (1, 8), (2, 1024)):
        assert not adapter.is_launchable((variant, blocks, threads), 65536, dtype)


def _check_gather_schedules(world, rank, port, cache_path):
    import torch.distributed as dist
    from pcie_comm import PcieIpcAllGatherWorkspace
    from pcie_comm.comm.pcie_ipc_ag_policy import (
        PcieIpcAllGatherLaunchConfig as Config,
        PcieIpcAllGatherVariant as Variant,
    )

    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl", init_method=f"tcp://127.0.0.1:{port}", world_size=world, rank=rank,
    )
    capacity = 65536 + 8
    configs = (
        Config(1, 32, Variant.COPY_ENGINE),
        Config(2, 64, Variant.LOSSLESS_RING),
        Config(4, 128, Variant.LOSSLESS_RECURSIVE_DOUBLING),
    )
    try:
        with PcieIpcAllGatherWorkspace(dist.group.WORLD, capacity, tune_cache=cache_path) as ws:
            if world == 4 or (world == 8 and ws.ordered_4plus4):
                configs += (
                    Config(3, 256, Variant.LOSSLESS_PUSH),
                    Config(1, 64, Variant.LOSSLESS_PUSH),
                )
            if world == 8:
                configs += (Config(1, 128, Variant.FLAT_PUSH),)
            if world == 8 and ws.ordered_4plus4:
                configs += (
                    Config(3, 256, Variant.ISLAND_PUSH),
                    Config(2, 128, Variant.RECURSIVE_DOUBLING),
                    Config(4, 64, Variant.LOSSLESS_RELAY_ONE),
                    Config(2, 64, Variant.LOSSLESS_RELAY_TWO),
                    Config(4, 64, Variant.LOSSLESS_ROTATING_RING),
                )
            for n in (8, capacity):
                x = torch.empty((1, n), dtype=torch.bfloat16, device="cuda")
                expected = x.new_empty((world, n))
                outputs = [torch.empty_like(expected) for _ in configs]
                x.fill_(rank + 1)
                dist.all_gather_into_tensor(expected, x)
                for cfg, out in zip(configs, outputs):
                    ws.all_gather(x, out=out, config=cfg)
                    assert torch.equal(out.view(torch.int16), expected.view(torch.int16))
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    for cfg, out in zip(configs, outputs):
                        ws.all_gather(x, out=out, config=cfg)
                for turn in range(7):
                    if turn == 6:
                        x.fill_(-7.96875)
                        x.view(torch.int16)[:, 256:258] = -1
                    elif turn == 5:
                        x.normal_()
                        x.view(torch.int16)[:, ::8192] = -32768
                    elif (rank + turn) % 3 == 0:
                        x.view(torch.int16).random_(-32768, 32768)
                        x.view(torch.int16)[0, :4] = torch.tensor(
                            [0, -32768, 0x7FC1, 0x7F80], dtype=torch.int16, device="cuda"
                        )
                    else:
                        x.fill_(rank + turn + 1)
                        if (rank + turn) % 3 == 1:
                            x.view(torch.int16)[:, ::256] = 0x5F80
                    dist.all_gather_into_tensor(expected, x)
                    if rank == turn % world:
                        torch.cuda._sleep(100000)
                    graph.replay()
                    for out in outputs:
                        assert torch.equal(out.view(torch.int16), expected.view(torch.int16))
                graph.reset()
    finally:
        dist.destroy_process_group()


@pytest.mark.gpu
@pytest.mark.parametrize("world", [2, 4, 8])
def test_gather_schedules_preserve_rank_order_and_bits_across_replays(world, tmp_path):
    from tests.helpers import multi_process_parallel

    if torch.cuda.device_count() < world:
        pytest.skip(f"requires {world} CUDA GPUs")
    if not all(
        torch.cuda.can_device_access_peer(i, j)
        for i in range(world) for j in range(world) if i != j
    ):
        pytest.skip("requires peer-accessible GPUs")
    multi_process_parallel(world, _check_gather_schedules, args=(str(tmp_path / "ag.json"),))


def test_ag_eager_and_graph_costs_are_selected_by_payload_and_survive_reload(monkeypatch, tmp_path):
    from pcie_comm.comm.tuning import state as state_module

    limit = 64 << 20
    sizes = (limit - 16, limit, limit + 16)
    path = str(tmp_path / "modes.json")
    ws = object.__new__(ag.PcieIpcAllGatherWorkspace)
    ws._world_size, ws._rank, ws._group = 8, 0, None
    ws._max_blocks, ws._max_numel = 64, sizes[-1] // 2
    ws._handle, ws._device = 1, torch.device("cpu")
    ws._dtype, ws._element_size = torch.bfloat16, 2
    ws._placement_fingerprint, ws._ordered_4plus4, ws._codec = "test", True, object()
    ws._joint_check = lambda *args, **kwargs: None
    measured = []
    graph = (int(ag.PcieIpcAllGatherVariant.LOSSLESS_RING), 2, 64)
    eager = (int(ag.PcieIpcAllGatherVariant.LOSSLESS_ROTATING_RING), 2, 128)

    def measure(adapter, size, dtype, *, use_cuda_graph, **kwargs):
        measured.append((size, use_cuda_graph))
        return {graph: 100 if use_cuda_graph else 200, eager: 200 if use_cuda_graph else 100}

    monkeypatch.setattr(state_module, "profile_payload", measure)

    def reload(mode):
        ws._tuning_state = PcieIpcCollectiveTuningState(
            ws, ag._TUNING_SPEC, tune_cache=path, tune_mode=mode
        )

    def winner(size):
        x = torch.empty((1, size // 2), dtype=ws.dtype)
        return int(ws.tuned_launch_config(x).variant)

    reload("graph")
    ws.tune(min_bytes=sizes[0], max_bytes=sizes[-1])
    assert all(graph_mode for _, graph_mode in measured)
    reload("eager")
    assert ws.tuning_envelope() is None  # Graph-only cache cannot win eager dispatch.
    measured.clear()
    ws.tune(min_bytes=sizes[0], max_bytes=sizes[-1])
    assert measured and not any(graph_mode for _, graph_mode in measured)

    for mode, expected in (("graph", graph), ("eager", eager)):
        reload(mode)
        assert all(winner(s) == expected[0] for s in sizes)

    reload("auto")
    assert [winner(s) for s in sizes] == [graph[0], eager[0], eager[0]]
    measured.clear()
    ws.tune(min_bytes=sizes[0], max_bytes=sizes[-1])
    assert all(graph_mode == (size < limit) for size, graph_mode in measured)
    assert set(measured) >= {(sizes[0], True), (limit, False)}
    measured.clear()
    ws.tune(min_bytes=limit, max_bytes=limit)
    assert measured == [(limit, False)]
    reload("auto")
    assert [winner(s) for s in sizes] == [graph[0], eager[0], eager[0]]
