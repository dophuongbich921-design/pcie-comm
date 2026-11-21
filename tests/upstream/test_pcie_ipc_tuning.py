"""Properties of the PCIe IPC autotuning layer that need no GPU."""

import ast
import inspect
import json
import textwrap
from types import SimpleNamespace

import pytest
import torch

from pcie_comm.autotuner import _json_to_tactic, _tactic_to_json
from pcie_comm.comm import pcie_ipc_policy as policy
from pcie_comm.comm import pcie_ipc_tuning as tuning
from pcie_comm.comm.pcie_ipc_policy import (
    MAX_BLOCKS,
    IpcLaunchConfig,
    IpcVariant,
    _is_launchable,
    get_pcie_ipc_launch_config,
)
from pcie_comm.comm.pcie_ipc_topology import PROFILE_ROOTCPLX, PROFILE_SWITCHPAIR
from pcie_comm.comm.tuning import EnvelopeTuningState, compile_envelope, profiler as prof_mod

_WORLD_SIZES = (2, 4, 8)


@pytest.mark.parametrize("world_size", _WORLD_SIZES)
def test_candidates_are_pure_and_launchable(world_size: int) -> None:
    first = tuning.candidate_tactics(world_size)
    assert first == tuning.candidate_tactics(world_size)
    assert len(first) == len(set(first)), "candidates must be distinct"
    for tactic in first:
        config = tuning.tactic_to_config(tactic)
        assert _is_launchable(world_size, config, MAX_BLOCKS), tactic


def test_candidate_rejections_match_the_documented_rules() -> None:
    grid = [
        (int(v), b, t) for v in IpcVariant for b in tuning.TUNE_BLOCKS for t in tuning.TUNE_THREADS
    ]

    rejected = set(grid) - set(tuning.candidate_tactics(8))
    expected_rejected = {
        (int(IpcVariant.STAGED), b, t)
        for b in tuning.TUNE_BLOCKS
        if b % 4 != 0
        for t in tuning.TUNE_THREADS
    } | {
        (int(v), b, t)
        for v in (IpcVariant.COPY_ENGINE_RING, IpcVariant.COPY_ENGINE_ISLAND)
        for b in tuning.TUNE_BLOCKS
        for t in tuning.TUNE_THREADS
        if b > policy.CE_MAX_PIECES or t != policy.CE_THREADS
    }
    expected_rejected |= {
        (int(v), b, t)
        for v in (
            IpcVariant.COPY_ENGINE_RING_MEMOP,
            IpcVariant.COPY_ENGINE_BUTTERFLY,
            IpcVariant.COPY_ENGINE_RDMA_RING,
            IpcVariant.LOSSLESS_CODEC,
        )
        for b in tuning.TUNE_BLOCKS
        for t in tuning.TUNE_THREADS
    }
    assert rejected == expected_rejected

    rejected4 = set(grid) - set(tuning.candidate_tactics(4))
    assert all(
        t[0]
        in (
            int(IpcVariant.FLAT_STAGED),
            int(IpcVariant.COPY_ENGINE_ISLAND),
            int(IpcVariant.COPY_ENGINE_RING_MEMOP),
            int(IpcVariant.COPY_ENGINE_BUTTERFLY),
            int(IpcVariant.COPY_ENGINE_RDMA_RING),
            int(IpcVariant.LOSSLESS_CODEC),
        )
        or (
            t[0] == int(IpcVariant.COPY_ENGINE_RING)
            and (t[1] > policy.CE_MAX_PIECES or t[2] != policy.CE_THREADS)
        )
        for t in rejected4
    )

    for tactic in tuning.candidate_tactics(2):
        assert tactic[0] in (
            int(IpcVariant.UNSTAGED),
            int(IpcVariant.STAGED),
        )


_MEASURED_WINNERS = {
    2: (
        (0, 8, 64),
        (0, 8, 128),
        (0, 8, 256),
        (0, 8, 512),
        (0, 12, 128),
        (0, 16, 64),
        (0, 16, 256),
        (0, 32, 64),
        (0, 32, 512),
        (0, 64, 64),
        (0, 96, 64),
        (0, 96, 256),
        (0, 128, 64),
        (1, 1, 256),
        (1, 8, 256),
        (1, 12, 256),
        (1, 16, 128),
        (1, 16, 256),
        (1, 16, 1024),
        (1, 32, 64),
        (1, 64, 64),
        (1, 128, 64),
    ),
    4: (
        (0, 16, 256),
        (0, 32, 512),
        (1, 1, 128),
        (1, 32, 256),
        (1, 32, 1024),
        (1, 96, 128),
        (1, 96, 1024),
        (1, 128, 256),
        (2, 1, 1024),
        (2, 2, 512),
        (2, 2, 1024),
    ),
    8: (
        (0, 2, 512),
        (0, 8, 256),
        (0, 12, 256),
        (0, 32, 1024),
        (1, 4, 512),
        (1, 8, 1024),
        (1, 96, 256),
        (2, 1, 256),
        (2, 1, 512),
        (2, 1, 1024),
        (2, 2, 1024),
        (3, 1, 64),
    ),
}

_MEASURED_PREFILL_WINNERS = (
    (4, 1536 * 4096 * 2, (2, 4, 1024)),
    (4, 3072 * 4096 * 2, (2, 8, 1024)),
    (4, 6144 * 4096 * 2, (2, 8, 1024)),
    (4, 12288 * 4096 * 2, (2, 8, 1024)),
    (8, 1024 * 6144 * 2, (2, 4, 512)),
    (8, 2048 * 6144 * 2, (2, 4, 512)),
    (8, 4096 * 6144 * 2, (2, 12, 512)),
    (8, 8192 * 6144 * 2, (2, 4, 1024)),
    (4, 1024 * 6144 * 2, (2, 128, 1024)),
    (4, 2048 * 6144 * 2, (2, 128, 1024)),
    (4, 4096 * 6144 * 2, (2, 128, 1024)),
    (4, 8192 * 6144 * 2, (2, 128, 1024)),
)


def test_survivor_count_is_bounded_by_constants_not_score_thresholds() -> None:
    """Survivor selection must depend only on reduced rankings and fixed caps."""
    assert isinstance(tuning.TUNE_SURVIVORS, int) and tuning.TUNE_SURVIVORS > 0
    tactics = [(0, 1, 64)] + [(0, b, 128) for b in (2, 4, 8, 12, 16, 32, 64, 96, 128)]
    divisors = {t: 16 for t in tactics}
    wrong = [0] * len(tactics)
    # Scaling measured latencies by an arbitrary factor must never change cardinality.
    s1 = prof_mod.select_survivors(tactics, wrong, [100 * (i + 1) for i in range(len(tactics))], divisors, max_survivors=4)
    s2 = prof_mod.select_survivors(tactics, wrong, [100_000 * (i + 1) for i in range(len(tactics))], divisors, max_survivors=4)
    assert s1 == s2
    assert len(s1) == 5 and s1[0] == tactics[0]


def _calls_in_source_order(fn) -> list[str]:
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    calls = sorted(
        (node for node in ast.walk(tree) if isinstance(node, ast.Call)),
        key=lambda node: (node.lineno, node.col_offset),
    )
    return [ast.unparse(node.func) for node in calls]


def test_the_barrier_precedes_the_first_collective_launch() -> None:
    calls = _calls_in_source_order(prof_mod.profile_payload)
    first_launch = calls.index("adapter.launch")
    barriers = [i for i, c in enumerate(calls[:first_launch]) if c == "_barrier"]
    assert barriers, f"a collective launch is issued before any barrier: {calls}"
    allocations = [
        i
        for i, c in enumerate(calls[:first_launch])
        if c in ("adapter.make_buffers", "torch.zeros", "torch.cuda.Event")
    ]
    assert allocations and max(allocations) < barriers[-1], calls


def test_timings_are_reduced_with_max(monkeypatch) -> None:
    seen = {}

    class _FakeDist:
        class ReduceOp:
            MAX = "max"

        @staticmethod
        def is_initialized():
            return True

        @staticmethod
        def all_reduce(tensor, op=None, group=None):
            seen["op"] = op

    monkeypatch.setattr(prof_mod, "dist", _FakeDist)
    tuning.reduce_timings(torch.tensor([1, 2]), group=object())
    assert seen["op"] == _FakeDist.ReduceOp.MAX


_CE_VARIANTS = (
    IpcVariant.COPY_ENGINE_RING,
    IpcVariant.COPY_ENGINE_ISLAND,
    IpcVariant.COPY_ENGINE_RING_MEMOP,
)


def _on_ce_plane(config) -> bool:
    return config.variant in _CE_VARIANTS


def _stranded(configs, order):
    warmed = []
    for config in configs:
        if all(config.variant != w.variant for w in warmed):
            warmed.append(config)
    previous = warmed[-1]
    escaped = set()
    for r in range(tuning.TUNE_RANK_ROUNDS):
        for i in order(len(configs), r):
            if _on_ce_plane(previous) == _on_ce_plane(configs[i]):
                escaped.add(i)
            previous = configs[i]
    return [c for i, c in enumerate(configs) if i not in escaped]


@pytest.mark.parametrize("n", [1, 2, 3, 121])
def test_each_ranking_round_times_every_candidate_once(n: int) -> None:
    for r in range(tuning.TUNE_RANK_ROUNDS):
        assert sorted(tuning._round_order(n, r)) == list(range(n)), (n, r)
    assert list(tuning._round_order(n, 0)) == list(range(n))


@pytest.mark.parametrize("world_size", [4, 8])
@pytest.mark.parametrize("profile", [PROFILE_ROOTCPLX, PROFILE_SWITCHPAIR])
@pytest.mark.parametrize("memop_supported", [False, True])
@pytest.mark.parametrize("numel", [64 * 1024, 1024 * 6144, 8192 * 6144])
def test_no_candidate_is_timed_behind_a_plane_switch_in_every_round(
    world_size: int, profile: str, memop_supported: bool, numel: int
) -> None:
    tactics = tuning.candidate_tactics(
        world_size, numel=numel, profile=profile, memop_supported=memop_supported
    )
    seed = get_pcie_ipc_launch_config(world_size, numel, 2)
    configs = [seed] + [tuning.tactic_to_config(t) for t in tactics]

    assert _stranded(configs, tuning._round_order) == []
    first_ce = next(c for c in configs if _on_ce_plane(c))
    assert first_ce in _stranded(configs, lambda n, r: range(n))


def test_the_ranking_rounds_take_their_order_from_round_order() -> None:
    src = inspect.getsource(prof_mod.profile_payload)
    loops = [
        node
        for node in ast.walk(ast.parse(textwrap.dedent(src)))
        if isinstance(node, ast.For)
        and isinstance(node.iter, ast.Call)
        and ast.unparse(node.iter.func) == "_round_order"
    ]
    assert len(loops) == 1, "the ranking rounds must iterate _round_order"
    assert ast.unparse(loops[0].target) == "i", ast.unparse(loops[0].target)


def test_the_prefill_screen_keeps_every_measured_prefill_winner() -> None:
    for world_size, payload, winner in _MEASURED_PREFILL_WINNERS:
        assert payload >= tuning.PREFILL_SCREEN_BYTES
        tactics = tuning.candidate_tactics(world_size, numel=payload // 2, elem_size=2)
        assert winner in tactics


def test_the_prefill_screen_only_applies_above_its_threshold() -> None:
    full = tuning.candidate_tactics(8)
    small = tuning.candidate_tactics(8, numel=1024, elem_size=2)
    assert small == full
    big = tuning.candidate_tactics(8, numel=tuning.PREFILL_SCREEN_BYTES, elem_size=2)
    assert set(big) < set(full)
    for _variant, _blocks, threads in big:
        assert threads >= tuning.PREFILL_MIN_THREADS


def test_the_grid_can_express_every_measured_winner() -> None:
    assert set(_MEASURED_WINNERS) == set(_WORLD_SIZES)
    for world_size, winners in sorted(_MEASURED_WINNERS.items()):
        unreachable = sorted(set(winners) - set(tuning.candidate_tactics(world_size)))
        assert not unreachable


@pytest.mark.parametrize("world_size", _WORLD_SIZES)
def test_tactics_survive_the_persistence_round_trip(world_size: int) -> None:
    for tactic in tuning.candidate_tactics(world_size):
        encoded = json.loads(json.dumps(_tactic_to_json(tactic)))
        assert _json_to_tactic(encoded) == tactic
    assert _json_to_tactic(json.loads(json.dumps(_tactic_to_json(-1)))) == -1


def test_tactic_codec_round_trips_and_rejects_nonsense() -> None:
    for world_size in _WORLD_SIZES:
        for tactic in tuning.candidate_tactics(world_size):
            assert tuning.config_to_tactic(tuning.tactic_to_config(tactic)) == tactic
    with pytest.raises(ValueError):
        tuning.tactic_to_config((0, 1))
    with pytest.raises(ValueError):
        tuning.tactic_to_config((99, 1, 128))


def test_resolve_falls_back_to_the_seed() -> None:
    seed = IpcLaunchConfig(32, 128, IpcVariant.UNSTAGED)
    resolve = tuning.resolve_tuned_config

    assert resolve(seed, tuning.TABLE_TACTIC, 8, MAX_BLOCKS) is seed
    assert resolve(seed, None, 8, MAX_BLOCKS) is seed
    assert resolve(seed, (1, 2), 8, MAX_BLOCKS) is seed
    assert resolve(seed, "nonsense", 8, MAX_BLOCKS) is seed
    assert resolve(seed, (99, 1, 128), 8, MAX_BLOCKS) is seed
    assert resolve(seed, (0, 128, 128), 8, 32) is seed
    assert resolve(seed, (int(IpcVariant.FLAT_STAGED), 1, 128), 4, MAX_BLOCKS) is seed
    assert resolve(seed, (int(IpcVariant.COPY_ENGINE_RING), 2, 256), 8, 1) is seed
    assert resolve(seed, (int(IpcVariant.STAGED_RING), 2, 256), 8, MAX_BLOCKS) == (
        IpcLaunchConfig(2, 256, IpcVariant.STAGED_RING)
    )


def test_cache_key_extras_separate_every_workspace_dimension() -> None:
    base = dict(
        world_size=8,
        profile=PROFILE_ROOTCPLX,
        max_blocks=128,
        max_numel=6144 * 128,
        dtype=torch.bfloat16,
    )
    reference = tuning.cache_key_extras(**base)
    assert reference == tuning.cache_key_extras(**base)
    assert isinstance(hash(reference), int)

    for field, other in (
        ("world_size", 4),
        ("profile", PROFILE_SWITCHPAIR),
        ("max_blocks", 32),
        ("max_numel", 6144 * 64),
        ("dtype", torch.float16),
        ("memop_supported", True),
    ):
        assert tuning.cache_key_extras(**{**base, field: other}) != reference, field


def test_workspace_coverage_isolates_workspace_dimensions_and_ignores_dtype(tmp_path) -> None:
    path = str(tmp_path / "ar_cov.json")
    base = dict(
        rank=0,
        world_size=4,
        device=torch.device("cpu"),
        dtype=torch.float16,
        profile=PROFILE_ROOTCPLX,
        max_blocks=128,
        max_numel=6144 * 128,
        memop_supported=False,
        pipeline_supported=False,
        rdma_signature=(),
        codec_supported=False,
        codec_signature=(),
        _joint_check=lambda *a, **kw: None,
    )
    state = EnvelopeTuningState(tuning.AllReduceTuningAdapter(SimpleNamespace(**base)), cache_path=path)
    assert not state.covers_workspace()

    env = compile_envelope(
        {8192: {(1, 8, 256): 1000}},
        {(1, 8, 256): 16},
        min_bytes=64,
        max_bytes=8192,
        base_divisor=16,
    )
    sig = state.signature_key(torch.float16)
    state._envelopes[sig] = env
    state._dirty_envelopes[sig] = env.to_dict()
    state._save(path)

    # Same workspace with bfloat16 reports covered (one workspace serves both 2B dtypes).
    bf16_state = EnvelopeTuningState(
        tuning.AllReduceTuningAdapter(SimpleNamespace(**{**base, "dtype": torch.bfloat16})),
        cache_path=path,
    )
    assert bf16_state.covers_workspace()

    for field, other in (
        ("max_numel", 6144 * 256),
        ("memop_supported", True),
        ("world_size", 8),
        ("max_blocks", 32),
        ("profile", PROFILE_SWITCHPAIR),
    ):
        other_state = EnvelopeTuningState(
            tuning.AllReduceTuningAdapter(SimpleNamespace(**{**base, field: other})),
            cache_path=path,
        )
        assert not other_state.covers_workspace(), field


def test_verdict_reduces_with_max_over_wrong(monkeypatch) -> None:
    calls = []

    class _FakeDist:
        class ReduceOp:
            MAX = "max"

        @staticmethod
        def is_initialized():
            return True

        @staticmethod
        def all_reduce(tensor, op=None, group=None):
            calls.append(op)

    monkeypatch.setattr(prof_mod, "dist", _FakeDist)
    tuning.reduce_verdict(torch.zeros(3, dtype=torch.int32), object())
    assert calls == [_FakeDist.ReduceOp.MAX]


def test_pack_config_is_injective_over_the_candidate_space() -> None:
    packed = {}
    for world_size in _WORLD_SIZES:
        for tactic in tuning.candidate_tactics(world_size):
            config = tuning.tactic_to_config(tactic)
            key = tuning.pack_config(config)
            assert packed.setdefault(key, config) == config


@pytest.mark.parametrize("world_size", [2, 4, 8])
def test_memop_candidate_requires_group_capability_and_single_piece(world_size):
    common = dict(world_size=world_size, numel=12 * 1024 * 1024 // 2)
    legacy = set(tuning.candidate_tactics(**common, memop_supported=False))
    enabled = set(tuning.candidate_tactics(**common, memop_supported=True))
    expected = {(6, 1, 256)} if world_size in (4, 8) else set()
    assert enabled - legacy == expected
    assert legacy <= enabled
    assert tuning.TUNE_RANK_ROUNDS == 3
