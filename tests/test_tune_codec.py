"""Candidate coverage and floating-point tuning contracts; no GPU required."""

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
    backend.world_size, backend.rdma = world, world == 8
    for config in codec:
        assert backend._config(config.blocks, config.threads) == (
            config.blocks,
            config.blocks + 128 * config.threads,
        )
    divisor = (1 if world == 2 else world) * 256
    small = tuning.candidate_tactics(world, numel=divisor * 3, codec_supported=True)
    assert {t[1] for t in small if t[0] == variant} == {1}
    assert not any(
        t[0] == variant
        for t in tuning.candidate_tactics(world, numel=divisor - 8, codec_supported=True)
    )


def test_all_registered_algorithms_are_reachable_in_a_supported_configuration():
    ar = set()
    for world in (2, 4, 8):
        ar.update(
            t[0]
            for t in tuning.candidate_tactics(
                world,
                numel=1 << 20,
                profile="rootcplx-noswitch",
                memop_supported=True,
                pipeline_supported=True,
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
                    shard_numel=1 << 20,
                    element_size=2,
                    max_blocks=64,
                    ordered_4plus4=world == 8,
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
            rdma_signature=(),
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
    [(True, 4096, True), (False, 4096, False), (True, 4096 - 8, False)],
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
        rdma_signature=(),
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
