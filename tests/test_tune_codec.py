"""Candidate coverage and floating-point tuning contracts; no GPU required."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from pcie_comm.comm import IpcLaunchConfig, IpcVariant
from pcie_comm.comm import pcie_ipc_ag as all_gather, pcie_ipc_rs as reduce_scatter
from pcie_comm.comm import pcie_ipc_tuning as tuning
from pcie_comm.comm._ag_rs import tuning as _ag_rs_tuning
from pcie_comm.comm._ag_rs.tuning import candidate_configs
from pcie_comm.comm.pcie_ipc_ar import PcieIpcAllReduceWorkspace
from pcie_comm.comm.pcie_ipc_lossless import LosslessAllReduceWorkspace
from pcie_comm.comm.pcie_ipc_policy import _is_launchable
from pcie_comm.comm.tuning import EnvelopeTuningState, compile_envelope, profile_payload
from pcie_comm.comm.tuning_data import floating_initializer, reduction_matches


@pytest.mark.parametrize("world", [2, 4, 8])
def test_codec_candidates_require_backend_and_obey_piece_alignment(world):
    variant = IpcVariant.LOSSLESS_CODEC
    inactive = tuning.candidate_tactics(world, numel=1 << 20)
    active = tuning.candidate_tactics(world, numel=1 << 20, codec_supported=True)
    assert not any(t[0] == variant for t in inactive)
    codec = [tuning.tactic_to_config(t) for t in active if t[0] == variant]
    assert codec
    assert IpcLaunchConfig({2: 16, 4: 4, 8: 2}[world], 64 if world == 8 else 128, variant) in codec
    assert all(_is_launchable(world, c, 128, 1 << 20) for c in codec)
    backend = object.__new__(LosslessAllReduceWorkspace)
    backend.world_size = world
    for config in codec:
        assert backend._config(config.blocks, config.threads) == (
            config.blocks,
            config.blocks + 128 * config.threads,
        )
    divisor = (1 if world == 2 else world) * 256
    small = tuning.candidate_tactics(world, numel=divisor * 3 + 8, codec_supported=True)
    assert {t[1] for t in small if t[0] == variant} == {c.blocks for c in codec}
    assert not any(
        t[0] == variant
        for t in tuning.candidate_tactics(world, numel=divisor - 1, codec_supported=True)
    )


def test_all_registered_algorithms_are_reachable_in_a_supported_configuration():
    ar = set()
    for world in (2, 4, 8):
        ar.update(
            t[0]
            for t in tuning.candidate_tactics(
                world,
                numel=64 << 19,
                profile="rootcplx-noswitch",
                memop_supported=True,
                pipeline_supported=True,
                ordered_4plus4=(world == 8),
                codec_supported=True,
            )
        )
    assert ar == set(IpcVariant)
    for module in (all_gather, reduce_scatter):
        spec = module._TUNING_SPEC
        covered = set()
        for world in (2, 4, 8):
            covered.update(
                c.variant
                for c in candidate_configs(
                    spec,
                    world_size=world,
                    shard_numel=64 << 19,
                    element_size=2,
                    max_blocks=64,
                    ordered_4plus4=world == 8,
                    codec_supported=True,
                )
            )
        assert covered == set(spec.variant_type)


def test_codec_cache_identity_and_tactic_roundtrip():
    args = (4, "single-switch", 128, 1 << 20, torch.bfloat16)
    base = tuning.cache_key_extras(*args)
    codec = tuning.cache_key_extras(*args, codec_supported=True, codec_signature=("gpu-a",))
    other = tuning.cache_key_extras(*args, codec_supported=True, codec_signature=("gpu-b",))
    assert len({base, codec, other}) == 3
    assert "normal-float-v1" in base
    config = IpcLaunchConfig(4, 128, IpcVariant.LOSSLESS_CODEC)
    assert tuning.tactic_to_config(tuning.config_to_tactic(config)) == config


def test_codec_cache_coverage_does_not_match_a_disabled_workspace(tmp_path):
    path = str(tmp_path / "ar.json")

    def make_ws(codec_supported: bool):
        return SimpleNamespace(
            rank=0,
            world_size=4,
            device=torch.device("cpu"),
            dtype=torch.bfloat16,
            profile="single-switch",
            max_blocks=128,
            max_numel=1 << 20,
            memop_supported=False,
            pipeline_supported=False,
            pipeline_signature=(),
            codec_supported=codec_supported,
            codec_signature=(),
            _joint_check=lambda *a, **kw: None,
        )

    enabled_state = EnvelopeTuningState(tuning.AllReduceTuningAdapter(make_ws(True)), cache_path=path)
    env = compile_envelope(
        {8192: {(9, 4, 128): 1000, (1, 1, 256): 2000}},
        {(9, 4, 128): 8192, (1, 1, 256): 16},
        min_bytes=64,
        max_bytes=8192,
        base_divisor=16,
    )
    sig = enabled_state.signature_key(torch.bfloat16)
    enabled_state._envelopes[sig] = env
    enabled_state._dirty_envelopes[sig] = env.to_dict()
    enabled_state._save(path)

    reloaded_enabled = EnvelopeTuningState(tuning.AllReduceTuningAdapter(make_ws(True)), cache_path=path)
    reloaded_disabled = EnvelopeTuningState(tuning.AllReduceTuningAdapter(make_ws(False)), cache_path=path)
    assert reloaded_enabled.covers_workspace()
    assert not reloaded_disabled.covers_workspace()


@pytest.mark.parametrize(
    "codec_supported,numel,expected_codec",
    [(True, 4096, True), (False, 4096, False), (True, 4096 - 8, True), (True, 4095, False)],
)
def test_adapter_rechecks_cached_codec_capability_and_alignment(
    codec_supported, numel, expected_codec
):
    ws = SimpleNamespace(
        world_size=4,
        max_blocks=128,
        codec_supported=codec_supported,
        pipeline_supported=False,
        memop_supported=False,
    )
    adapter = tuning.AllReduceTuningAdapter(ws)
    assert adapter.is_launchable((9, 4, 128), numel * 2, torch.bfloat16) == expected_codec


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_tuning_samples_are_fractional_signed_finite(dtype):
    torch.manual_seed(42)
    inp = floating_initializer((32, 256), dtype, torch.device("cpu"))
    assert inp.dtype == dtype and inp.is_contiguous()
    assert torch.isfinite(inp).all()
    assert (inp < 0).any() and (inp > 0).any()
    assert (inp.float() != inp.float().round()).any()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("world", [2, 4, 8])
def test_verification_accepts_roundoff_but_rejects_corruption(dtype, world):
    torch.manual_seed(42)
    inputs = floating_initializer((world, 4096), dtype, torch.device("cpu"))
    reference = inputs.float().sum(0)
    magnitude = inputs.float().abs().sum(0)
    sequential = inputs[0].clone()
    for inp in inputs[1:]:
        sequential = (sequential.float() + inp.float()).to(dtype)
    assert reduction_matches(sequential, reference, magnitude, world)
    wrong = sequential.clone()
    wrong[0] += 4
    assert not reduction_matches(wrong, reference, magnitude, world)
    for value in (float("nan"), float("inf")):
        wrong[0] = value
        assert not reduction_matches(wrong, reference, magnitude, world)
    assert not reduction_matches(torch.zeros_like(sequential), reference, magnitude, world)


def test_workspace_routes_codec_to_its_own_backend():
    calls = []
    backend = SimpleNamespace(launch=lambda *args: calls.append(args))
    ws = object.__new__(PcieIpcAllReduceWorkspace)
    ws._codec = backend
    ws.world_size, ws.max_blocks = 4, 128
    inp = torch.empty(1, 4096, dtype=torch.bfloat16)
    out = torch.empty_like(inp)
    config = IpcLaunchConfig(4, 128, IpcVariant.LOSSLESS_CODEC)
    ws._launch(inp, out, config)
    assert len(calls) == 1
    assert calls[0][0] is inp and calls[0][1] is out
    assert calls[0][2] == 4 + 128 * 128
    with pytest.raises(ValueError):
        ws._launch(inp, out, config, enable_pdl=True)
    ws._codec = None
    with pytest.raises(ValueError):
        ws._launch(inp, out, config)


@pytest.mark.parametrize("bad_codec", [False, True])
def test_codec_is_verified_and_ranked_on_the_same_bf16_input(monkeypatch, bad_codec):
    seed = IpcLaunchConfig(1, 128, IpcVariant.UNSTAGED)
    tactic = (int(IpcVariant.LOSSLESS_CODEC), 1, 128)
    seen = []

    def launch(sample, out, config):
        seen.append(sample)
        out.copy_((sample.float() * 2).to(sample.dtype))
        if bad_codec and config.variant == IpcVariant.LOSSLESS_CODEC:
            out[0, 0] = float("nan")

    ws = SimpleNamespace(
        rank=0,
        world_size=2,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        max_blocks=128,
        max_numel=8192,
        profile="single-switch",
        memop_supported=False,
        pipeline_supported=False,
        codec_supported=True,
        group=object(),
        launch_config=lambda _: seed,
        _launch=launch,
        rebind_stream=lambda: None,
        _joint_check=lambda *a, **kw: None,
    )
    adapter = tuning.AllReduceTuningAdapter(ws)
    monkeypatch.setattr(tuning, "candidate_tactics", lambda *a, **kw: (tactic,))
    monkeypatch.setattr(tuning.dist, "all_reduce", lambda tensor, **kw: tensor.mul_(2))
    from pcie_comm.comm.tuning import profiler as prof_mod

    monkeypatch.setattr(prof_mod.dist, "barrier", lambda **kw: None)
    monkeypatch.setattr(
        prof_mod.dist,
        "all_reduce",
        lambda tensor, op=None, **kw: None if op is not None else tensor.mul_(2),
    )

    timings = profile_payload(adapter, 8192, torch.bfloat16, warmup=1, repeat=2)
    assert tuning.config_to_tactic(seed) in timings
    assert (tactic in timings) != bad_codec
    assert seen and all(sample is seen[0] for sample in seen)


@pytest.mark.parametrize("module", [all_gather, reduce_scatter])
def test_ag_rs_generate_floats_and_reject_corrupt_outputs(module):
    spec = module._TUNING_SPEC
    ws = SimpleNamespace(
        dtype=torch.bfloat16,
        device=torch.device("cpu"),
        world_size=4,
        element_size=2,
        max_numel=4096,
        max_blocks=64,
        ordered_4plus4=False,
        placement_fingerprint="test",
        group=None,
        rank=0,
        _tuning_input_shape=lambda b, h: (4 * b if spec.reduction else b, h),
        _tuning_output_shape=lambda inp: (
            inp.shape[0] // 4 if spec.reduction else inp.shape[0] * 4,
            inp.shape[1],
        ),
        _tuning_shard_numel=lambda inp: inp.numel() // 4 if spec.reduction else inp.numel(),
        _tuning_reference=lambda inp, out: out.copy_(
            inp.view(4, -1, inp.shape[1]).sum(0) if spec.reduction else inp.repeat(4, 1)
        ),
        rebind_stream=lambda: None,
        _joint_check=lambda *a, **kw: None,
    )
    adapter = _ag_rs_tuning.CollectiveEnvelopeAdapter(ws, spec)
    inp, out, ref, abs_sum = adapter.make_buffers(2048, torch.bfloat16)
    assert inp.dtype == torch.bfloat16
    assert (inp.float() != inp.float().round()).any()
    good_out = ref.to(torch.bfloat16)
    assert adapter.check_correct(good_out, ref, abs_sum)
    assert not adapter.check_correct(torch.zeros_like(out), ref, abs_sum)


def test_reduce_scatter_times_bf16_output_with_the_verified_input(monkeypatch, tmp_path):
    spec = reduce_scatter._TUNING_SPEC
    config = spec.config_type(1, 128, spec.grid_variants[0])
    verified = []

    def launch(inp, out, cfg):
        assert inp.dtype == out.dtype == torch.bfloat16
        verified.append(inp)
        out.copy_(inp[:1].float().mul(4).to(inp.dtype))

    def reference(inp, out):
        assert inp.dtype == out.dtype == torch.float32
        out.copy_(inp[:1] * 4)

    ws = SimpleNamespace(
        dtype=torch.bfloat16,
        device=torch.device("cpu"),
        rank=0,
        world_size=4,
        group=None,
        max_blocks=64,
        max_numel=256,
        element_size=2,
        ordered_4plus4=False,
        placement_fingerprint="test",
        _joint_check=lambda *a, **kw: None,
        rebind_stream=lambda: None,
        _tuning_input_shape=lambda b, h: (4 * b, h),
        _tuning_output_shape=lambda inp: (inp.shape[0] // 4, inp.shape[1]),
        _tuning_shard_numel=lambda inp: inp.numel() // 4,
        _tuning_reference=reference,
        _launch=launch,
        launch_config=lambda inp: config,
    )
    state = _ag_rs_tuning.PcieIpcCollectiveTuningState(
        ws, spec, tune_batches=(1,), tune_cache=str(tmp_path / "tune.json")
    )
    monkeypatch.setattr(_ag_rs_tuning, "candidate_configs", lambda *a, **kw: (config,))
    assert state.tune([256], warmup=1, repeat=2) == {(1, 256): config}
    assert verified and all(sample is verified[0] for sample in verified)


@pytest.mark.parametrize("world", [2, 4, 8])
@pytest.mark.parametrize("tokens", [256, 2048, 4096, 8192])
@pytest.mark.parametrize("pieces", [2, 4])
def test_prefill_codec_candidates_include_two_and_four_pieces(world, tokens, pieces):
    candidates = tuning.candidate_tactics(world, numel=tokens * 5120, codec_supported=True)
    for grid in tuning.TUNE_CODEC_GRIDS:
        assert (int(IpcVariant.LOSSLESS_CODEC), pieces, grid) in candidates


def test_codec_kernel_revision_invalidates_previous_tuning_cache(tmp_path, monkeypatch):
    path = str(tmp_path / "ar_rev.json")
    ws = SimpleNamespace(
        rank=0,
        world_size=4,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        profile="single-switch",
        max_blocks=128,
        max_numel=1 << 20,
        memop_supported=False,
        pipeline_supported=False,
        pipeline_signature=(),
        codec_supported=True,
        codec_signature=(),
        _joint_check=lambda *a, **kw: None,
    )
    monkeypatch.setattr(tuning, "CODEC_TUNING_VERSION", "lossless-v1")
    old_state = EnvelopeTuningState(tuning.AllReduceTuningAdapter(ws), cache_path=path)
    env = compile_envelope(
        {8192: {(1, 1, 256): 1000}},
        {(1, 1, 256): 16},
        min_bytes=64,
        max_bytes=8192,
        base_divisor=16,
    )
    sig = old_state.signature_key(torch.bfloat16)
    old_state._envelopes[sig] = env
    old_state._dirty_envelopes[sig] = env.to_dict()
    old_state._save(path)

    monkeypatch.undo()
    new_state = EnvelopeTuningState(tuning.AllReduceTuningAdapter(ws), cache_path=path)
    assert not new_state.covers_workspace()

def test_codec_and_ce_reach_graph_timing_when_all_divisors_match():
    from pcie_comm.comm.tuning.profiler import select_survivors

    tactics = [(0, i, 128) for i in range(1, 10)] + [(7, 1, 256), (9, 1, 128)]
    survivors = select_survivors(tactics, [0] * len(tactics), list(range(len(tactics))),
                                 dict.fromkeys(tactics, 16), max_survivors=8)
    assert {t[0] for t in survivors} == {0, 7, 9}
    assert len(survivors) == 9


@pytest.mark.parametrize("threshold", [512, 256, 0])
def test_graph_and_eager_batch_winners_survive_reload(tmp_path, monkeypatch, threshold):
    from pcie_comm.comm.tuning import state as state_module

    path = str(tmp_path / "ar.json")
    ws = object.__new__(PcieIpcAllReduceWorkspace)
    ws.rank, ws.world_size, ws.group = 0, 4, None
    ws.max_blocks, ws.max_numel = 128, 32768
    ws.dtype, ws.device = torch.bfloat16, torch.device("cpu")
    ws.profile, ws.memop_supported = "single-switch", False
    ws._handle, ws._stream = 1, None
    ws.elem_size = 2
    contracts = []

    def joint(contract, what, **kwargs):
        contracts.append(contract)
        if contract["error"]:
            raise ValueError(contract["error"])

    ws._joint_check = joint
    adapter = tuning.AllReduceTuningAdapter(ws)

    def reload():
        ws._tuning_state = EnvelopeTuningState(
            adapter, cache_path=path, tune_batches=(256, 512, 1024)
        )

    reload()
    raw_seed = (int(IpcVariant.UNSTAGED), 1, 128)
    graph = (int(IpcVariant.STAGED), 1, 256)
    eager = (int(IpcVariant.COPY_ENGINE_RING), 1, 256)
    measured = set()

    def measure(adapter, payload_bytes, dtype, *, use_cuda_graph, **kwargs):
        measured.add((payload_bytes, use_cuda_graph))
        return {raw_seed: 9000, graph if use_cuda_graph else eager: 1000}

    # Load the previous graph-only format and preserve other workspace entries on upgrade.
    legacy = compile_envelope(
        {16384: {graph: 2000}}, {graph: 16}, min_bytes=16, max_bytes=65536, base_divisor=16
    ).to_dict()
    key = ws._tuning_state.signature_key()
    other = '["another-workspace"]'
    Path(path).write_text(
        json.dumps({"format_version": 2, "envelopes": {key: legacy, other: legacy}})
    )
    reload()
    assert ws.tuning_envelope(batch=1024).select(16384) == graph

    monkeypatch.setattr(state_module, "profile_payload", measure)
    options = {} if threshold == 512 else {"cudagraph_max_batch": threshold}
    result = ws.tune([8, 16, 32], **options)
    assert any(c.get("cudagraph_max_batch") == threshold for c in contracts)
    for (batch, hidden), config in result.items():
        assert (batch * hidden * 2, batch <= threshold) in measured
        assert tuning.config_to_tactic(config) == (graph if batch <= threshold else eager)
    if threshold == 0:
        assert not any(graph_mode for _, graph_mode in measured)

    reload()
    # All of these inputs have the same byte count. Keep the runtime cache hot
    # while crossing the threshold in both directions, including a 3-D input.
    for shape in ((256, 32), (512, 16), (1024, 8), (32, 32, 8), (8192,), (256, 32)):
        inp = torch.empty(shape, dtype=ws.dtype)
        batch = inp.numel() // inp.shape[-1]
        expected = graph if batch <= threshold else eager
        assert tuning.config_to_tactic(ws.tuned_launch_config(inp)) == expected
        assert ws.tuning_envelope(batch=batch).select(inp.numel() * 2) == expected

    previous = Path(path).read_bytes()
    assert json.loads(previous)["envelopes"][other] == legacy

    def fail(*args, **kwargs):
        if not kwargs["use_cuda_graph"]:
            raise RuntimeError("injected eager failure")
        return measure(*args, **kwargs)

    monkeypatch.setattr(state_module, "profile_payload", fail)
    with pytest.raises(RuntimeError, match="injected eager failure"):
        ws.tune([8, 16], cudagraph_max_batch=256)
    assert Path(path).read_bytes() == previous
    assert ws.tuning_envelope(batch=512).select(16384) == (graph if 512 <= threshold else eager)
    for invalid in (-1, 1.5, None):
        with pytest.raises(ValueError, match="nonnegative integer"):
            ws.tune([8], cudagraph_max_batch=invalid)


def test_eager_timing_launches_each_iteration_and_waits_for_completion(monkeypatch):
    from contextlib import nullcontext
    from pcie_comm.comm.tuning import profiler

    events = []
    adapter = SimpleNamespace(group=None, launch=lambda *args: events.append("launch"))
    inp = SimpleNamespace(device=torch.device("cuda"))
    stream = SimpleNamespace(synchronize=lambda: events.append("sync"))
    monkeypatch.setattr(torch.cuda, "stream", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "CUDAGraph", lambda: pytest.fail("captured eager timing"))
    monkeypatch.setattr(profiler, "_barrier", lambda _: events.append("barrier"))
    monkeypatch.setattr(profiler, "_group_device", lambda *_: torch.device("cpu"))
    # Sorted times are [10, 20, 70, 400]. The benchmark uses the upper median.
    stamps = iter((100, 120, 200, 600, 650, 660, 700, 770))
    group = object()

    def clock():
        events.append("clock")
        return next(stamps)

    def worst_rank(timing, ranks):
        assert ranks is group and timing.item() == 70
        timing.fill_(81)

    monkeypatch.setattr(profiler.time, "perf_counter_ns", clock)
    monkeypatch.setattr(profiler, "reduce_timings", worst_rank)
    ns = profiler._time_tactic_ns(adapter, inp, None, (), 2, 4, group, stream, False)
    assert ns == 81
    assert events == ["launch", "launch", "sync", "barrier", "sync"] + [
        "clock", "launch", "sync", "clock"
    ] * 4


@pytest.mark.parametrize("threshold,graph_allowed", [("omitted", False), (0, False), (512, True)])
@pytest.mark.parametrize("include_small", [False, True])
def test_large_all_reduce_tune_uses_eager_by_default(tmp_path, monkeypatch, threshold, graph_allowed, include_small):
    from pcie_comm.comm.tuning import state as state_module

    size = 64 << 20
    ws = object.__new__(PcieIpcAllReduceWorkspace)
    ws.rank, ws.world_size, ws.group = 0, 8, None
    ws.max_blocks, ws.max_numel = 128, size // 2
    ws.dtype, ws.device = torch.bfloat16, torch.device("cpu")
    ws.profile, ws.memop_supported = "two-islands", False
    ws._handle, ws._stream = 1, None
    ws.elem_size = 2
    ws._joint_check = lambda *args, **kwargs: None
    ws._tuning_state = EnvelopeTuningState(
        tuning.AllReduceTuningAdapter(ws), cache_path=str(tmp_path / "ar.json")
    )
    modes = []
    def measure(adapter, payload_bytes, dtype, *, use_cuda_graph, **kwargs):
        modes.append((payload_bytes, use_cuda_graph))
        tactic = (int(IpcVariant.UNSTAGED), 1, 128) if use_cuda_graph else (int(IpcVariant.STAGED), 4, 256)
        return {tactic: 1000}

    monkeypatch.setattr(state_module, "profile_payload", measure)
    kwargs = {} if threshold == "omitted" else {"cudagraph_max_batch": threshold}
    ws.tune(min_bytes=size - (16 if include_small else 0), max_bytes=size, **kwargs)
    assert modes and ((size, True) in modes) == graph_allowed
    if include_small:
        assert ((size - 16, True) in modes) == (threshold != 0)
    # The 1-D input has batch 1. Even this small batch must use the eager winner for a large payload.
    wanted = IpcVariant.UNSTAGED if graph_allowed else IpcVariant.STAGED
    ws._tuning_state = EnvelopeTuningState(
        tuning.AllReduceTuningAdapter(ws), cache_path=str(tmp_path / "ar.json")
    )
    assert ws.tuned_launch_config(torch.empty(ws.max_numel, dtype=ws.dtype)).variant == wanted


@pytest.mark.parametrize("existing_graph", [False, True])
def test_large_only_auto_ar_fit_does_not_replace_small_batch_policy(tmp_path, monkeypatch, existing_graph):
    from pcie_comm.comm.tuning import state as state_module

    limit = 64 << 20
    ws = object.__new__(PcieIpcAllReduceWorkspace)
    ws.rank, ws.world_size, ws.group = 0, 8, None
    ws.max_blocks, ws.max_numel = 128, limit // 2
    ws.dtype, ws.device = torch.bfloat16, torch.device("cpu")
    ws.profile, ws.memop_supported = "two-islands", False
    ws.elem_size, ws._handle, ws._stream = 2, 1, None
    ws._joint_check = lambda *args, **kwargs: None

    def reload():
        ws._tuning_state = EnvelopeTuningState(
            tuning.AllReduceTuningAdapter(ws), cache_path=str(tmp_path / "auto.json")
        )

    graph = (int(IpcVariant.UNSTAGED), 1, 128)
    eager = (int(IpcVariant.STAGED), 4, 256)
    def measure(adapter, size, dtype, *, use_cuda_graph, **kwargs):
        assert not use_cuda_graph or size < limit
        return {graph if use_cuda_graph else eager: 100}

    monkeypatch.setattr(state_module, "profile_payload", measure)
    reload()
    small = torch.empty(256, dtype=ws.dtype)
    large = torch.empty(ws.max_numel, dtype=ws.dtype)
    if existing_graph:
        ws.tune(min_bytes=512, max_bytes=512)
    expected = tuning.tactic_to_config(graph) if existing_graph else ws.launch_config(small)
    assert ws.tuned_launch_config(small) == expected
    ws.tune(min_bytes=limit, max_bytes=limit)
    for fresh_process in (False, True):
        if fresh_process:
            if not existing_graph:
                # Old v3 auto caches used cutoff zero for a large-only fit.
                path = tmp_path / "auto.json"
                data = json.loads(path.read_text())
                next(iter(data["envelopes"].values()))["cudagraph_max_batch"] = 0
                path.write_text(json.dumps(data))
            reload()
        assert (ws.tuning_envelope(batch=1) is not None) == existing_graph
        assert ws.tuned_launch_config(large) == tuning.tactic_to_config(eager)
        assert ws.tuned_launch_config(small) == expected
