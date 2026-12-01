"""Regression checks for maintaining and shipping the PCIe fork independently."""

from pathlib import Path
import subprocess
import sys
import textwrap

from pcie_comm.autotuner.autotuner import _collect_metadata, _classify_metadata_mismatches
from pcie_comm.version import __version__

ROOT = Path(__file__).resolve().parents[1]


def test_sources_resolve_without_flashinfer():
    subprocess.run([sys.executable, str(ROOT / "tools/check_standalone.py")], check=True)


def test_every_package_module_imports_with_flashinfer_blocked():
    code = textwrap.dedent("""
        import importlib
        import importlib.abc
        import pkgutil
        import sys

        attempted = []
        class BlockFlashInfer(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0].startswith('flashinfer'):
                    attempted.append(fullname)
                    raise ImportError('FlashInfer must not be used by pcie_comm')
        sys.meta_path.insert(0, BlockFlashInfer())
        import pcie_comm
        for module in pkgutil.walk_packages(pcie_comm.__path__, 'pcie_comm.'):
            importlib.import_module(module.name)
        assert not attempted, attempted
        assert not any(name.startswith('flashinfer') for name in sys.modules)
        from pcie_comm import _deepjit_cache
        assert _deepjit_cache.digest('standalone')
    """)
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True, timeout=60)


def test_cache_metadata_uses_our_version_and_invalidates_legacy_identity():
    current = _collect_metadata()
    assert current["pcie_comm_version"] == __version__
    assert "flashinfer_version" not in current
    legacy = dict(current)
    legacy["flashinfer_version"] = legacy.pop("pcie_comm_version")
    hard, soft = _classify_metadata_mismatches(legacy, current)
    assert not hard
    assert soft == {"pcie_comm_version": (None, __version__)}


def test_upstream_extractor_cannot_overwrite_maintained_sources():
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools/vendor_flashinfer.py"),
            str(ROOT),
            "--output",
            str(ROOT / "pcie_comm"),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "must not overwrite maintained code" in result.stderr


def test_managed_autotune_default_cache_root_honors_env(monkeypatch, tmp_path):
    from pcie_comm.autotune_cache import get_default_cache_root
    from pcie_comm.comm._ag_rs import tuning as ag_rs_tuning
    from pcie_comm.comm import pcie_ipc_ag as ag_mod
    from pcie_comm.comm import pcie_ipc_tuning as ar_tuning
    import torch

    monkeypatch.delenv("PCIE_COMM_AUTOTUNE_CACHE_DIR", raising=False)
    monkeypatch.delenv("PCIE_COMM_AUTOTUNE_DIR", raising=False)
    monkeypatch.setenv("PCIE_COMM_CACHE_DIR", str(tmp_path / "root"))
    assert get_default_cache_root() == tmp_path / "root" / "autotune"
    assert ar_tuning.default_cache_path(4) == str(
        tmp_path / "root" / "autotune" / "pcie_ipc_all_reduce_ws4.json"
    )
    assert ag_rs_tuning.default_cache_path(
        ag_mod._TUNING_SPEC, 4, torch.bfloat16, "fp"
    ) == str(tmp_path / "root" / "autotune" / "pcie_ipc_all_gather_ws4_bfloat16_fp.json")

    monkeypatch.setenv("PCIE_COMM_AUTOTUNE_DIR", str(tmp_path / "override"))
    assert get_default_cache_root() == tmp_path / "override"


def test_benchmark_modules_import_as_package():
    import importlib

    for mod in (
        "benchmarks.bench_collectives",
        "benchmarks.bench_tp8_islands",
        "benchmarks.check_tp8_eager_selection",
    ):
        importlib.import_module(mod)
