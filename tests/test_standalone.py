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
