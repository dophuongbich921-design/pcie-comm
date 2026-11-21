import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from pcie_comm.comm import pcie_ipc_ag as all_gather, pcie_ipc_rs as reduce_scatter
from pcie_comm.comm._ag_rs.tuning import PcieIpcCollectiveTuningState, config_to_tactic
from pcie_comm.comm.tuning import compile_envelope


def test_autotuner_selects_minimum_and_reloads_after_restart(tmp_path):
    path = str(tmp_path / "autotune.json")
    results = []
    for mode in ("cold", "warm"):
        result = subprocess.run(
            [sys.executable, "-m", "tests.config_worker", path, mode],
            text=True,
            capture_output=True,
            timeout=60,
            check=True,
        )
        results.append(json.loads(result.stdout.strip().splitlines()[-1]))
    assert results == [{"tactic": 1, "measurements": 3}, {"tactic": 1, "measurements": 0}]


@pytest.mark.parametrize("module", [all_gather, reduce_scatter])
def test_collective_config_persists_and_placement_invalidates(tmp_path, module, monkeypatch):
    spec = module._TUNING_SPEC
    seed = spec.config_type(blocks=1, threads=128, variant=spec.grid_variants[0])
    winner = spec.config_type(blocks=2, threads=128, variant=spec.grid_variants[0])
    tactic = config_to_tactic(winner)
    ws = SimpleNamespace(
        rank=0,
        world_size=4,
        dtype=torch.bfloat16,
        element_size=2,
        ordered_4plus4=False,
        placement_fingerprint="placement-a",
        max_blocks=4,
        max_numel=1024,
        launch_config=lambda _: seed,
        _tuning_shard_numel=lambda inp: inp.numel() // 4 if spec.reduction else inp.numel(),
        _joint_check=lambda *a, **kw: None,
    )
    path = str(tmp_path / "collective.json")
    rows = 4 if spec.reduction else 1
    inp = torch.empty(rows, 1024, dtype=ws.dtype)
    state = PcieIpcCollectiveTuningState(ws, spec, tune_cache=path)
    env = compile_envelope(
        {2048: {tactic: 1000}},
        {tactic: 16},
        min_bytes=16,
        max_bytes=2048,
        base_divisor=16,
    )
    sig_key = state._state.signature_key(ws.dtype)
    state._state._envelopes[sig_key] = env
    state._state._dirty_envelopes[sig_key] = env.to_dict()
    state._state._save(path)

    restored = PcieIpcCollectiveTuningState(ws, spec, tune_cache=path)
    assert restored.tuned_launch_config(inp) == winner
    # Any other shape with the same or interpolated payload also hits the envelope.
    other_inp = torch.empty(rows * 2, 512, dtype=ws.dtype)
    assert restored.tuned_launch_config(other_inp) == winner

    def forbidden(*_):
        raise AssertionError("resolved configuration must not reread disk")

    monkeypatch.setattr(Path, "read_bytes", forbidden)
    restored._state._envelopes.clear()
    assert restored.tuned_launch_config(inp) == winner
    monkeypatch.undo()

    ws.placement_fingerprint = "placement-b"
    changed = PcieIpcCollectiveTuningState(ws, spec, tune_cache=path)
    assert changed.tuned_launch_config(inp) == seed
