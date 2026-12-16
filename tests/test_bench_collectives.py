"""CPU contract tests for the eager benchmark and its public tuning entry points."""

from types import SimpleNamespace

import pytest
import torch

from benchmarks import bench_collectives as bench
from benchmarks import check_tp8_eager_selection as selection
from pcie_comm.comm import IpcVariant, PcieIpcAllGatherVariant


@pytest.mark.parametrize(
    "op,legacy,push",
    [
        ("ar", IpcVariant.LOSSLESS_ISLAND_3BIT, IpcVariant.LOSSLESS_PUSH),
        (
            "ag",
            PcieIpcAllGatherVariant.LOSSLESS_ROTATING_RING_3BIT,
            PcieIpcAllGatherVariant.LOSSLESS_PUSH,
        ),
    ],
)
def test_eager_check_requires_an_exact_winner(op, legacy, push):
    command = ["--op", op, "--cache", "cache.json", "--output", "report.json", "--tune"]
    assert selection.parse_args(command).expect_variant is legacy
    assert (
        selection.parse_args([*command, "--expect-variant", legacy.name]).expect_variant is legacy
    )
    args = selection.parse_args([*command, "--expect-variant", "LOSSLESS_PUSH"])
    assert args.expect_variant is push
    assert selection.launch_fields(SimpleNamespace(variant=push, blocks=8, threads=512)) == {
        "blocks": 8,
        "threads": 512,
    }
    assert selection.launch_fields(SimpleNamespace(variant=legacy, blocks=2, threads=128)) == {
        "pieces": 2,
        "grid": 128,
    }
    with pytest.raises(SystemExit):
        selection.parse_args([*command, "--expect-variant", "any"])
    other = "ag" if op == "ar" else "ar"
    with pytest.raises(SystemExit):
        selection.parse_args([*command, "--op", other, "--expect-variant", legacy.name])
    with pytest.raises(SystemExit):
        selection.parse_args([*command, "--per-rank-mib", "32"])


def test_eager_time_includes_dispatch_and_stream_completion_only(monkeypatch):
    ticks = [0]
    dispatched = []

    def advance(ns):
        ticks[0] += ns

    stream = SimpleNamespace(synchronize=lambda: advance(5000))
    monkeypatch.setattr(bench, "perf_counter_ns", lambda: ticks[0])
    monkeypatch.setattr(bench.torch.cuda, "current_stream", lambda: stream)
    monkeypatch.setattr(bench.torch.cuda, "synchronize", lambda: advance(5000))
    monkeypatch.setattr(bench.dist, "barrier", lambda: advance(7000))
    monkeypatch.setattr(bench.dist, "all_reduce", lambda *a, **kw: None)
    tensor = torch.tensor
    monkeypatch.setattr(bench.torch, "tensor", lambda val, **kw: tensor(val))
    monkeypatch.setattr(
        bench.torch.cuda,
        "Event",
        lambda *a, **kw: pytest.fail("CUDA event timing in eager mode"),
    )
    monkeypatch.setattr(
        bench.torch.cuda,
        "CUDAGraph",
        lambda: pytest.fail("graph constructed in eager mode"),
    )

    def launch():
        dispatched.append(ticks[0])
        advance(3000)

    us = bench.time_callable(
        launch,
        mode="eager",
        warmup=1,
        iters=5,
        graph_steps=100,
        prepare_eager=lambda: advance(90000),
    )
    assert us == 8.0
    assert len(dispatched) == 6


@pytest.mark.parametrize("op", ["ar", "ag", "rs"])
@pytest.mark.parametrize("pcie_first", [True, False])
def test_eager_benchmark_tunes_in_measurement_mode_and_reuses_input(
    monkeypatch, tmp_path, op, pcie_first
):
    constructors, tuning, calls = [], [], []
    sentinel = torch.ones(1, 4096, dtype=torch.bfloat16)

    class Workspace:
        def __init__(self, **kw):
            constructors.append(kw)

        def tune(self, **kw):
            tuning.append(kw)

        def prepare(self, shapes):
            pass

        def all_reduce(self, inp, out):
            calls.append("pcie")
            assert torch.equal(inp, sentinel)

        def all_gather(self, inp, out):
            calls.append("pcie")

        def reduce_scatter(self, inp, out):
            calls.append("pcie")

        def destroy(self):
            pass

    def all_reduce(inp):
        calls.append("nccl")
        assert torch.equal(inp, sentinel)
        inp.add_(7)

    def run(fn, *, prepare_eager=None, **kw):
        assert kw["mode"] == "eager"
        for _ in range(3):
            if prepare_eager:
                prepare_eager()
            fn()
        return 1000.0

    monkeypatch.setattr(bench, "PcieIpcAllReduceWorkspace", Workspace)
    monkeypatch.setattr(bench, "PcieIpcAllGatherWorkspace", Workspace)
    monkeypatch.setattr(bench, "PcieIpcReduceScatterWorkspace", Workspace)
    monkeypatch.setattr(
        bench, "make_tensor", lambda shape, dtype, *a: torch.ones(shape, dtype=dtype)
    )
    empty = torch.empty
    monkeypatch.setattr(
        bench.torch, "empty", lambda shape, *, device, dtype: empty(shape, dtype=dtype)
    )
    monkeypatch.setattr(bench.dist, "all_reduce", all_reduce)
    monkeypatch.setattr(
        bench.dist, "all_gather_into_tensor", lambda *a: calls.append("nccl")
    )
    monkeypatch.setattr(
        bench.dist, "reduce_scatter_tensor", lambda *a: calls.append("nccl")
    )
    monkeypatch.setattr(bench, "time_callable", run)
    cli = ["--tune", "--tune-cache-dir", str(tmp_path)]
    if pcie_first:
        cli.append("--pcie-first")
    args = bench.build_parser().parse_args(cli)
    bench.run_op_benchmark(op, [8192], torch.bfloat16, args, 0, 8)
    first, second = ("pcie", "nccl") if pcie_first else ("nccl", "pcie")
    assert calls == [first] * 3 + [second] * 3
    if op == "ar":
        assert tuning[0]["cudagraph_max_batch"] == 0
        assert constructors[0]["tune_cache"].endswith("_eager.json")
    else:
        assert constructors[0]["tune_mode"] == "eager"
    assert tuning[0]["max_bytes"] == (8192 if op == "ar" else 1024)


def test_pooled_input_has_five_outliers_per_block_and_rank_identity(monkeypatch):
    ones = torch.ones
    monkeypatch.setattr(
        bench.torch, "ones", lambda shape, *, device, dtype: ones(shape, dtype=dtype)
    )
    inp = bench.make_tensor((1, 520), torch.bfloat16, "pooled", 7)
    assert torch.isfinite(inp).all()
    bits = inp.view(torch.int16).flatten()
    for block in bits.split(256):
        assert torch.all(block[:5] == 0x5380)
        assert block[5] == 0x3F80 + 7
        assert torch.all(block[6:] == 0x3F80)
    assert (
        bench.build_parser().parse_args(["--distribution", "pooled"]).distribution
        == "pooled"
    )
    with pytest.raises(ValueError, match="BF16"):
        bench.make_tensor((1, 256), torch.float16, "pooled", 0)


def test_public_mode_counts_use_the_final_codec_schedule(monkeypatch):
    calls = []

    def counts(*, pieces):
        calls.append(pieces)
        return (0, 1, 3)

    ws = SimpleNamespace(_codec=SimpleNamespace(compression_mode_counts=counts))
    monkeypatch.setattr(bench.dist, "all_reduce", lambda counts: counts.mul_(8))
    for op, variant in (
        ("ag", PcieIpcAllGatherVariant.LOSSLESS_ROTATING_RING),
        ("ar", IpcVariant.LOSSLESS_ISLAND),
    ):
        cfg = SimpleNamespace(variant=variant, blocks=4)
        assert bench.encoded_piece_counts(op, ws, cfg, "cpu") == {
            "raw": 0,
            "compact": 8,
            "pooled": 24,
        }
    cfg = SimpleNamespace(variant=PcieIpcAllGatherVariant.RECURSIVE_DOUBLING, blocks=2)
    assert bench.encoded_piece_counts("ag", ws, cfg, "cpu") is None
    for op, variant in (
        ("ag", PcieIpcAllGatherVariant.LOSSLESS_PUSH),
        ("ar", IpcVariant.LOSSLESS_PUSH),
    ):
        cfg = SimpleNamespace(variant=variant, blocks=32)
        assert bench.encoded_piece_counts(op, ws, cfg, "cpu") is None
    assert calls == [4, 4]
