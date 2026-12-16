"""CPU contract tests for the standalone vLLM PCIe IPC AllReduce adapter."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
import torch.distributed as dist

from pcie_comm.integrations.vllm import (
    DEFAULT_PRESET_TOKEN_TIERS,
    ENV_CUDAGRAPH_MAX_BATCH,
    ENV_CUDAGRAPH_MAX_BATCH_COMPAT,
    ENV_MAX_TOKENS,
    ENV_MAX_TOKENS_COMPAT,
    VllmPcieIpcAllReduce,
    build_vllm_config,
    resolve_cudagraph_max_batch,
    resolve_workspace_batches,
)


def test_resolve_workspace_batches_includes_exact_non_power_of_two_max_tokens(monkeypatch):
    monkeypatch.delenv(ENV_MAX_TOKENS, raising=False)
    monkeypatch.delenv(ENV_MAX_TOKENS_COMPAT, raising=False)

    batches = resolve_workspace_batches((1, 2, 4, 8, 16, 32, 64, 128, 256, 512), max_tokens=8196)
    assert batches == (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 8196)
    assert batches[-1] == 8196


def test_resolve_workspace_batches_env_precedence(monkeypatch):
    monkeypatch.setenv(ENV_MAX_TOKENS_COMPAT, "2048")
    assert resolve_workspace_batches((1, 8, 512))[-1] == 2048

    monkeypatch.setenv(ENV_MAX_TOKENS, "8196")
    batches = resolve_workspace_batches((1, 8, 512))
    assert batches[-1] == 8196
    assert 4096 in batches and 8192 in batches

    # Explicit argument overrides env vars.
    assert resolve_workspace_batches((1, 8, 512), max_tokens=0) == (1, 8, 512)


def test_resolve_cudagraph_max_batch_precedence(monkeypatch):
    monkeypatch.delenv(ENV_CUDAGRAPH_MAX_BATCH, raising=False)
    monkeypatch.delenv(ENV_CUDAGRAPH_MAX_BATCH_COMPAT, raising=False)

    # Defaults to max(capture_sizes) when capture_sizes is non-empty.
    assert resolve_cudagraph_max_batch((1, 16, 256, 512)) == 512
    assert resolve_cudagraph_max_batch(()) == "auto"

    # Legacy and canonical env vars.
    monkeypatch.setenv(ENV_CUDAGRAPH_MAX_BATCH_COMPAT, "256")
    assert resolve_cudagraph_max_batch((1, 512)) == 256

    monkeypatch.setenv(ENV_CUDAGRAPH_MAX_BATCH, "0")
    assert resolve_cudagraph_max_batch((1, 512)) == 0

    monkeypatch.setenv(ENV_CUDAGRAPH_MAX_BATCH, "auto")
    assert resolve_cudagraph_max_batch((1, 512)) == "auto"

    # Explicit argument wins over env.
    assert resolve_cudagraph_max_batch((1, 512), cudagraph_max_batch=128) == 128


@pytest.mark.parametrize("bad_value", [True, False, -1, 1.5, "512"])
def test_strict_int_validation_rejects_bool_and_invalid_values(bad_value):
    with pytest.raises(ValueError):
        resolve_workspace_batches((1, 8), max_tokens=bad_value)  # type: ignore[arg-type]

    if bad_value != "512":
        with pytest.raises(ValueError):
            resolve_cudagraph_max_batch(
                (1, 8), cudagraph_max_batch=bad_value  # type: ignore[arg-type]
            )


def test_build_vllm_config_separates_workspace_limit_and_graph_boundary(monkeypatch, tmp_path):
    monkeypatch.setenv("PCIE_COMM_AUTOTUNE_DIR", str(tmp_path))
    monkeypatch.delenv(ENV_MAX_TOKENS, raising=False)
    monkeypatch.delenv(ENV_MAX_TOKENS_COMPAT, raising=False)
    monkeypatch.delenv(ENV_CUDAGRAPH_MAX_BATCH, raising=False)
    monkeypatch.delenv(ENV_CUDAGRAPH_MAX_BATCH_COMPAT, raising=False)

    cfg = build_vllm_config(
        hidden_dim=5120,
        dtype=torch.bfloat16,
        capture_sizes=(1, 2, 4, 8, 16, 32, 64, 128, 256, 512),
        max_tokens=8196,
        world_size=4,
    )
    assert cfg.workspace_max_tokens == 8196
    assert cfg.max_numel == 8196 * 5120
    assert cfg.cudagraph_max_batch == 512
    assert cfg.tune_cache == str(tmp_path / "vllm" / "ar_tp4_bfloat16_h5120_tok8196_cg512.json")
    assert all(t in cfg.batches for t in DEFAULT_PRESET_TOKEN_TIERS if t <= 8196)
    assert 8196 in cfg.batches


def test_vllm_adapter_lifecycle_dispatch_and_fallback(monkeypatch, tmp_path):
    monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 4)

    created = {}

    class FakeWorkspace:
        def __init__(self, **kwargs):
            created["init"] = kwargs
            self.tune_calls = []
            self.prepare_calls = []
            self.destroyed = False

        def tune(self, hiddens, **kwargs):
            self.tune_calls.append((list(hiddens), kwargs))
            return {}

        def prepare(self, shapes, **kwargs):
            self.prepare_calls.append((list(shapes), kwargs))

        def all_reduce(self, inp, out=None):
            res = inp * 2
            if out is not None:
                out.copy_(res)
                return out
            return res

        def rebind_stream(self):
            created["rebound"] = True

        def destroy(self):
            self.destroyed = True

    cache_path = Path(tmp_path) / "cache" / "vllm-ar.json"
    fake_group = SimpleNamespace(name="tp4")

    with VllmPcieIpcAllReduce(
        group=fake_group,  # type: ignore[arg-type]
        device="cpu",
        hidden_dim=64,
        dtype=torch.bfloat16,
        capture_sizes=(1, 8, 512),
        max_tokens=8196,
        tune_cache=cache_path,
        workspace_cls=FakeWorkspace,
    ) as comm:
        assert not comm.disabled
        assert cache_path.parent.exists()
        assert created["init"]["max_numel"] == 8196 * 64
        assert comm.workspace is not None
        assert comm.workspace.tune_calls == [
            ([64], {"dtype": torch.bfloat16, "tune_group": None, "cudagraph_max_batch": 512})
        ]
        assert comm.workspace.prepare_calls[0][0][-1] == (8196, 64)

        # In-bounds tensor hits workspace.
        x = torch.ones((16, 64), dtype=torch.bfloat16)
        with comm.capture():
            y = comm.all_reduce(x)
        assert y is not None and torch.equal(y, x * 2)
        assert comm.hit_count == 1
        assert comm.fallback_count == 0

        # Out-of-bounds tensor falls back cleanly (returns None).
        big = torch.ones((8200, 64), dtype=torch.bfloat16)
        assert comm.all_reduce(big) is None
        assert comm.fallback_count == 1

        # Wrong dtype or non-contiguous tensor falls back cleanly.
        assert comm.all_reduce(torch.ones((16, 64), dtype=torch.float32)) is None
        assert comm.all_reduce(torch.ones((64, 16), dtype=torch.bfloat16).t()) is None
        assert comm.fallback_count == 3

        comm.rebind_stream()
        assert created.get("rebound") is True
        ws_ref = comm.workspace

    assert ws_ref.destroyed is True
    assert comm.disabled is True


@pytest.mark.parametrize(
    ("world_size", "dtype"),
    [
        (3, torch.bfloat16),
        (4, torch.float32),
    ],
)
def test_vllm_adapter_disables_gracefully_for_unsupported_configs(monkeypatch, world_size, dtype):
    monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: world_size)

    ws_factory = MagicMock()
    comm = VllmPcieIpcAllReduce(
        group=SimpleNamespace(),  # type: ignore[arg-type]
        device="cpu",
        hidden_dim=64,
        dtype=dtype,
        workspace_cls=ws_factory,
    )
    assert comm.disabled is True
    assert comm.disabled_reason is not None
    assert ws_factory.call_count == 0
    assert comm.all_reduce(torch.ones((4, 64), dtype=dtype)) is None


def test_vllm_adapter_rejects_scalar_unaligned_and_non_pack_inputs(monkeypatch):
    monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 4)

    class FakeWorkspace:
        def __init__(self, **kwargs):
            self.device = torch.device("cpu")

        def tune(self, hiddens, **kwargs):
            return {}

        def prepare(self, shapes, **kwargs):
            pass

        def all_reduce(self, inp, out=None):
            return inp

        def destroy(self):
            pass

    comm = VllmPcieIpcAllReduce(
        group=SimpleNamespace(),  # type: ignore[arg-type]
        device="cuda",  # overridden by workspace.device
        hidden_dim=64,
        dtype=torch.bfloat16,
        capture_sizes=(1, 8),
        workspace_cls=FakeWorkspace,
    )
    assert comm.device == torch.device("cpu")

    # 0-D scalar tensor falls back cleanly.
    assert comm.all_reduce(torch.tensor(1.0, dtype=torch.bfloat16)) is None
    # Payload not divisible by 16 bytes (6 bytes) falls back cleanly.
    assert comm.all_reduce(torch.ones((3,), dtype=torch.bfloat16)) is None
    # Contiguous view with non-16-byte-aligned data_ptr falls back cleanly.
    unaligned = torch.ones((16,), dtype=torch.bfloat16)[1:9]
    assert unaligned.is_contiguous() and unaligned.data_ptr() % 16 != 0
    assert comm.all_reduce(unaligned) is None
    assert comm.fallback_count == 3
    assert comm.hit_count == 0
    comm.close()


def test_vllm_adapter_resolves_device_and_cleans_up_on_init_failure(monkeypatch):
    monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 4)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)

    from pcie_comm.integrations.vllm import _resolve_device

    assert _resolve_device(0) == torch.device("cuda", 0)
    assert _resolve_device("cuda") == torch.device("cuda", 2)
    assert _resolve_device("cuda:1") == torch.device("cuda", 1)

    destroyed = []

    class FailingWorkspace:
        def __init__(self, **kwargs):
            self.device = torch.device("cpu")

        def tune(self, hiddens, **kwargs):
            raise RuntimeError("tune failed")

        def prepare(self, shapes, **kwargs):
            pass

        def destroy(self):
            destroyed.append(True)

    with pytest.raises(RuntimeError, match="tune failed"):
        VllmPcieIpcAllReduce(
            group=SimpleNamespace(),  # type: ignore[arg-type]
            device="cpu",
            hidden_dim=64,
            dtype=torch.bfloat16,
            capture_sizes=(1, 8),
            workspace_cls=FailingWorkspace,
        )
    assert destroyed == [True]
