"""Public collective imports and unified tuning contracts; no CUDA execution required."""

import importlib
import inspect
from types import SimpleNamespace

import pytest
import torch

from pcie_comm.comm import pcie_ipc_ag as all_gather, pcie_ipc_ar, pcie_ipc_rs as reduce_scatter
from pcie_comm.comm import pcie_ipc_tuning as ar_tuning
from pcie_comm.comm._ag_rs import tuning as _ag_rs_tuning
from pcie_comm.comm.pcie_ipc_ar import PcieIpcAllReduceWorkspace
from pcie_comm.comm.pcie_ipc_policy import IpcLaunchConfig, IpcVariant
from pcie_comm.comm.tuning import EnvelopeTuningState


def test_all_reduce_tune_keys_match_prepare_shapes(tmp_path):
    winner = IpcLaunchConfig(2, 128, IpcVariant.LOSSLESS_CODEC)
    seed = IpcLaunchConfig(1, 256, IpcVariant.STAGED)
    ws = object.__new__(PcieIpcAllReduceWorkspace)
    ws._handle = 1
    ws.device = torch.device("cpu")
    ws.dtype = torch.bfloat16
    ws.elem_size = 2
    ws.group = None
    ws.world_size = 4
    ws.rank = 0
    ws.max_numel = 4096
    ws.max_blocks = 128
    ws.profile = "single-switch"
    ws.memop_supported = False
    ws.pipeline_supported = False
    ws.rdma_signature = ()
    ws.codec_supported = True
    ws.codec_signature = ()
    ws._tune_cache = str(tmp_path / "ar.json")
    ws._joint_check = lambda *args, **kwargs: []
    ws.rebind_stream = lambda: None
    ws.launch_config = lambda inp: seed
    ws._launch = lambda inp, out, cfg, enable_pdl=False: out.copy_(inp)
    ws._tuning_state = EnvelopeTuningState(
        ar_tuning.AllReduceTuningAdapter(ws),
        cache_path=ws._tune_cache,
        tune_batches=(2, 4),
    )

    # Inject controlled latency favoring LOSSLESS_CODEC over seed.
    from pcie_comm.comm.tuning import state as tuning_state_mod

    orig_profile = tuning_state_mod.profile_payload
    try:
        tuning_state_mod.profile_payload = lambda adapter, payload_bytes, dtype, **kw: {
            ar_tuning.config_to_tactic(seed): 5000,
            ar_tuning.config_to_tactic(winner): 1000,
        }
        shapes = [(2, 1024), (4, 1024)]
        tuned = ws.tune([1024])
        prepared = ws.prepare(shapes)
        assert tuned == prepared == {shape: winner for shape in shapes}
    finally:
        tuning_state_mod.profile_payload = orig_profile


@pytest.mark.parametrize("module", [all_gather, reduce_scatter])
def test_ag_rs_tune_returns_batch_hidden_keys(module, monkeypatch, tmp_path):
    spec = module._TUNING_SPEC
    config = spec.config_type(1, 128, spec.grid_variants[0])
    reduction = spec.reduction
    workspace = SimpleNamespace(
        dtype=torch.bfloat16,
        device=torch.device("cpu"),
        rank=0,
        world_size=4,
        group=None,
        max_blocks=64,
        max_numel=128,
        element_size=2,
        ordered_4plus4=False,
        placement_fingerprint="test",
        _joint_check=lambda *args, **kwargs: None,
        rebind_stream=lambda: None,
        _tuning_input_shape=lambda batch, hidden: ((4 if reduction else 1) * batch, hidden),
        _tuning_output_shape=lambda inp: (
            inp.shape[0] // 4 if reduction else inp.shape[0] * 4,
            inp.shape[1],
        ),
        _tuning_shard_numel=lambda inp: inp.numel() // 4 if reduction else inp.numel(),
        _tuning_reference=lambda inp, out: out.copy_(
            inp.view(4, -1, inp.shape[1]).sum(0) if reduction else inp.repeat(4, 1)
        ),
        _launch=lambda inp, out, cfg: out.copy_(
            (inp.float().view(4, -1, inp.shape[1]).sum(0).to(inp.dtype))
            if reduction
            else inp.repeat(4, 1)
        ),
        launch_config=lambda inp: config,
    )
    state = _ag_rs_tuning.PcieIpcCollectiveTuningState(
        workspace, spec, tune_batches=(2, 4), tune_cache=str(tmp_path / "tune.json")
    )
    monkeypatch.setattr(_ag_rs_tuning, "candidate_configs", lambda *args, **kwargs: (config,))
    cls = module.PcieIpcReduceScatterWorkspace if reduction else module.PcieIpcAllGatherWorkspace
    public_workspace = object.__new__(cls)
    public_workspace._tuning_state = state

    assert public_workspace.tune([32]) == {(2, 32): config, (4, 32): config}
    assert public_workspace.tuning_envelope() is not None


@pytest.mark.parametrize(
    "canonical,legacy,class_name",
    [
        ("pcie_ipc_ag", "all_gather", "PcieIpcAllGatherWorkspace"),
        ("pcie_ipc_rs", "reduce_scatter", "PcieIpcReduceScatterWorkspace"),
    ],
)
def test_peer_collective_modules_preserve_legacy_imports(canonical, legacy, class_name):
    current = importlib.import_module(f"pcie_comm.comm.{canonical}")
    previous = importlib.import_module(f"pcie_comm.comm.pcie_ipc_collectives.{legacy}")
    assert current is previous
    assert getattr(current, class_name).__module__ == f"pcie_comm.comm.{canonical}"


def test_all_reduce_uses_shared_runtime():
    lifecycle = importlib.import_module("pcie_comm.comm.runtime.lifecycle")
    assert pcie_ipc_ar.bind_stream is lifecycle.bind_stream
    assert pcie_ipc_ar.joint_check is lifecycle.joint_check


def test_codec_is_enabled_by_default_and_remains_a_tuning_candidate():
    parameters = inspect.signature(PcieIpcAllReduceWorkspace).parameters
    assert parameters["enable_codec"].default is True
    for world in (2, 4, 8):
        candidates = ar_tuning.candidate_tactics(world, numel=8192 * 5120, codec_supported=True)
        assert any(tactic[0] == IpcVariant.LOSSLESS_CODEC for tactic in candidates)


def test_envelope_tuner_selects_and_dispatches_codec_without_explicit_config(tmp_path, monkeypatch):
    seed = IpcLaunchConfig(1, 256, IpcVariant.STAGED_RING)
    dispatched = []
    ws = object.__new__(PcieIpcAllReduceWorkspace)
    ws._handle = 1
    ws.device = torch.device("cpu")
    ws.dtype = torch.bfloat16
    ws.elem_size = 2
    ws.group = None
    ws.rank = 0
    ws.world_size = 4
    ws.profile = "pcieswitch-pairs"
    ws.max_blocks = 128
    ws.max_numel = 4096
    ws.memop_supported = False
    ws.pipeline_supported = False
    ws.rdma_signature = ()
    ws.codec_supported = True
    ws.codec_signature = ()
    ws._codec = SimpleNamespace(launch=lambda inp, out, code: out.copy_(inp))
    ws._pipeline = None
    ws._stream = None
    ws._tune_cache = str(tmp_path / "codec.json")
    ws._joint_check = lambda *a, **kw: []
    ws.launch_config = lambda inp: seed
    ws._check_stream = lambda: None

    def record_launch(inp, out, config, enable_pdl=False):
        dispatched.append(config)
        out.copy_(inp)

    ws._launch = record_launch
    ws._tuning_state = EnvelopeTuningState(
        ar_tuning.AllReduceTuningAdapter(ws),
        cache_path=ws._tune_cache,
    )

    from pcie_comm.comm.tuning import profiler as prof_mod

    monkeypatch.setattr(
        prof_mod,
        "_time_tactic_ns",
        lambda adapter, inp, out, tactic, *a: 1000
        if tactic[0] == int(IpcVariant.LOSSLESS_CODEC)
        else 10_000,
    )
    ws.tune()
    dispatched.clear()
    inp = torch.ones(4, 1024, dtype=torch.bfloat16)
    ws.all_reduce(inp)
    assert dispatched[-1].variant == IpcVariant.LOSSLESS_CODEC
