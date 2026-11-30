"""Tests for 1D payload lower-envelope fitting, crossover bisection, and alignment fallback."""

import json
from types import SimpleNamespace

import pytest
import torch

from pcie_comm.comm import (
    CompiledEnvelope,
    IpcLaunchConfig,
    IpcVariant,
    pcie_ipc_ag as all_gather,
    pcie_ipc_rs as reduce_scatter,
    pcie_ipc_tuning as ar_tuning,
)
from pcie_comm.comm._ag_rs.tuning import PcieIpcCollectiveTuningState
from pcie_comm.comm.pcie_ipc_ar import PcieIpcAllReduceWorkspace
from pcie_comm.comm.tuning import (
    ENVELOPE_CACHE_FORMAT_VERSION,
    EnvelopeTuningState,
    search_envelope,
)


def test_crossover_bisection_and_alignment_pareto_fallback():
    """Verify exact crossover localization and zero-cliff fallback on unaligned payloads."""
    unstaged = (0, 16, 256)  # divisor = 16 B
    staged_ring = (2, 4, 256)  # divisor = 16 B
    butterfly = (7, 2, 256)  # divisor = 128 B
    codec_p8 = (9, 8, 128)  # divisor = 16384 B

    divisors = {
        unstaged: 16,
        staged_ring: 16,
        butterfly: 128,
        codec_p8: 16384,
    }

    def synthetic_latency_ns(tactic, s: int) -> int:
        if tactic == unstaged:
            # Fast launch, steep slope + congestion knee above 256 KiB
            knee = max(0, s - 262_144) * 50_000 // 1_000_000
            return 3500 + (40_000 * s) // 1_000_000 + knee
        if tactic == staged_ring:
            return 9500 + (22_000 * s) // 1_000_000
        if tactic == butterfly:
            return 10_500 + (17_000 * s) // 1_000_000
        if tactic == codec_p8:
            return 16_500 + (9_500 * s) // 1_000_000
        raise AssertionError(tactic)

    full_sweeps = []
    narrow_probes = []

    def measure(payload_bytes: int, contenders, extra_keep):
        pool = list(divisors) if contenders is None else list(contenders)
        if contenders is None:
            full_sweeps.append(payload_bytes)
        else:
            narrow_probes.append((payload_bytes, tuple(contenders)))
        return {
            t: synthetic_latency_ns(t, payload_bytes)
            for t in pool
            if payload_bytes >= divisors[t] and payload_bytes % divisors[t] == 0
        }

    envelope = search_envelope(
        min_bytes=64,
        max_bytes=16 * 1024 * 1024,
        base_divisor=16,
        max_divisor=16384,
        divisor_fn=divisors.__getitem__,
        measure_fn=measure,
    )

    assert narrow_probes, "adaptive bisection must refine intervals where winners cross"
    assert all(len(cands) <= 4 for _, cands in narrow_probes)

    # Small decode: unstaged wins.
    assert envelope.select(4096) == unstaged
    assert envelope.select(65536) == unstaged

    # True crossover unstaged (3500 + 0.04S + knee) vs butterfly (10500 + 0.017S)
    # occurs right around ~274 KiB; check accuracy within tight window.
    assert envelope.select(200 * 1024) == unstaged
    assert envelope.select(340 * 1024) == butterfly

    # Above ~800 KiB:
    # - 16 KiB-aligned payload selects codec_p8
    # - 128 B-aligned (ragged batch, not 16 KiB-aligned) smoothly falls back to butterfly
    # - 16 B-aligned (not 128 B-aligned) smoothly falls back to staged_ring (never unstaged!)
    large_base = 2 * 1024 * 1024
    assert envelope.select(large_base) == codec_p8
    assert envelope.select(large_base + 128) == butterfly
    assert envelope.select(large_base + 16) == staged_ring

    # JSON round-trip preserves identical dispatch and physical bandwidth metadata.
    encoded = json.loads(json.dumps(envelope.to_dict()))
    restored = CompiledEnvelope.from_dict(encoded)
    assert restored == envelope
    assert restored.intervals[-1].pareto_tiers[0].effective_gbps == pytest.approx(105.26, rel=1e-2)


def test_zero_arg_and_max_bytes_tune_work_for_ar_ag_and_rs(tmp_path, monkeypatch):
    """AR, AG, and RS all support zero-arg ws.tune() and optional max_bytes."""
    from pcie_comm.comm.tuning import profiler as prof_mod

    # AllReduce zero-arg tune() and cross-hidden 1D reuse
    seed = IpcLaunchConfig(1, 256, IpcVariant.STAGED)
    ws_ar = object.__new__(PcieIpcAllReduceWorkspace)
    ws_ar._handle = 1
    ws_ar.device = torch.device("cpu")
    ws_ar.dtype = torch.bfloat16
    ws_ar.elem_size = 2
    ws_ar.group = None
    ws_ar.rank = 0
    ws_ar.world_size = 4
    ws_ar.profile = "single-switch"
    ws_ar.max_blocks = 128
    ws_ar.max_numel = 256 * 1024
    ws_ar.memop_supported = False
    ws_ar.pipeline_supported = True
    ws_ar.pipeline_signature = ("ce-ipc-v2",)
    ws_ar.codec_supported = True
    ws_ar.codec_signature = ()
    ws_ar._tune_cache = str(tmp_path / "ar_unified.json")
    ws_ar._joint_check = lambda *a, **kw: []
    ws_ar.rebind_stream = lambda: None
    ws_ar.launch_config = lambda inp: seed
    ws_ar._launch = lambda inp, out, cfg, enable_pdl=False: out.copy_(inp)
    ws_ar._tuning_state = EnvelopeTuningState(
        ar_tuning.AllReduceTuningAdapter(ws_ar),
        cache_path=ws_ar._tune_cache,
    )

    def fake_ar_time(adapter, inp, out, tactic, *a):
        s = inp.numel() * inp.element_size()
        if tactic[0] == int(IpcVariant.LOSSLESS_CODEC):
            return 14_000 + s // 100
        if tactic[0] == int(IpcVariant.COPY_ENGINE_BUTTERFLY):
            return 9_000 + s // 40
        return 3_000 + s // 10

    monkeypatch.setattr(prof_mod, "_time_tactic_ns", fake_ar_time)
    sampled = ws_ar.tune(max_bytes=512 * 1024)
    assert sampled and max(sampled) <= 512 * 1024
    assert ws_ar.tuning_envelope() is not None

    # Three distinct regimes along the fitted lower envelope:
    # 32 KiB -> SM, 256 KiB -> Butterfly, 384 KiB -> Lossless Codec.
    small_cfg = ws_ar.tuned_launch_config(torch.empty(4, 4096, dtype=torch.bfloat16))
    assert small_cfg.variant in (IpcVariant.UNSTAGED, IpcVariant.STAGED, IpcVariant.STAGED_RING)
    mid_cfg = ws_ar.tuned_launch_config(torch.empty(32, 4096, dtype=torch.bfloat16))
    assert mid_cfg.variant == IpcVariant.COPY_ENGINE_BUTTERFLY
    c1 = ws_ar.tuned_launch_config(torch.empty(48, 4096, dtype=torch.bfloat16))
    c2 = ws_ar.tuned_launch_config(torch.empty(24, 8192, dtype=torch.bfloat16))
    assert c1 == c2 and c1.variant == IpcVariant.LOSSLESS_CODEC

    # AG and RS zero-arg tune() + arbitrary unseen batch lookup (no exact-shape miss!)
    for module in (all_gather, reduce_scatter):
        spec = module._TUNING_SPEC
        fast_cfg = spec.config_type(2, 128, spec.grid_variants[0])
        seed_cfg = spec.config_type(1, 64, spec.grid_variants[0])
        reduction = spec.reduction
        ws = SimpleNamespace(
            dtype=torch.bfloat16,
            device=torch.device("cpu"),
            rank=0,
            world_size=4,
            group=None,
            max_blocks=64,
            max_numel=16 * 1024,
            element_size=2,
            ordered_4plus4=False,
            placement_fingerprint="fp-unified",
            _joint_check=lambda *a, **kw: None,
            rebind_stream=lambda: None,
            _tuning_input_shape=lambda b, h: ((4 if reduction else 1) * b, h),
            _tuning_output_shape=lambda inp: (
                inp.shape[0] // 4 if reduction else inp.shape[0] * 4,
                inp.shape[1],
            ),
            _tuning_shard_numel=lambda inp: inp.numel() // 4 if reduction else inp.numel(),
            _tuning_reference=lambda inp, out: out.copy_(
                inp.view(4, -1, inp.shape[1]).sum(0) if reduction else inp.repeat(4, 1)
            ),
            _launch=lambda inp, out, cfg: out.copy_(
                inp.float().view(4, -1, inp.shape[1]).sum(0).to(inp.dtype)
                if reduction
                else inp.repeat(4, 1)
            ),
            launch_config=lambda inp: seed_cfg,
        )
        monkeypatch.setattr(
            prof_mod,
            "_time_tactic_ns",
            lambda adapter, inp, out, tactic, *a: 1000
            if tactic == (int(fast_cfg.variant), fast_cfg.blocks, fast_cfg.threads)
            else 8000,
        )
        cache_file = str(tmp_path / f"{spec.cache_stem}.json")
        state = PcieIpcCollectiveTuningState(ws, spec, tune_cache=cache_file)
        state.tune()

        saved = json.loads((tmp_path / f"{spec.cache_stem}.json").read_text())
        assert saved["format_version"] == ENVELOPE_CACHE_FORMAT_VERSION

        # Unseen odd batch=7, hidden=384 hits the compiled envelope instead of falling back to seed!
        rows = 4 * 7 if reduction else 7
        unseen = torch.empty(rows, 384, dtype=torch.bfloat16)
        assert state.tuned_launch_config(unseen) == fast_cfg


def test_legacy_v1_cache_file_upgrades_cleanly_without_crashing(tmp_path):
    cache_path = tmp_path / "legacy.json"
    cache_path.write_text(json.dumps({"format_version": 1, "entries": {"old": [0, 1, 128]}}))
    ws = SimpleNamespace(
        rank=0,
        world_size=4,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        profile="single-switch",
        max_blocks=128,
        max_numel=4096,
        memop_supported=False,
        pipeline_supported=False,
        pipeline_signature=(),
        codec_supported=False,
        codec_signature=(),
        _joint_check=lambda *a, **kw: None,
    )
    state = EnvelopeTuningState(ar_tuning.AllReduceTuningAdapter(ws), cache_path=str(cache_path))
    assert not state.covers_workspace()
