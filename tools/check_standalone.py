"""Check that the source tree or a built wheel contains independent PCIe sources.

Usage: python tools/check_standalone.py [--wheel dist/pcie_comm-....whl]
No CUDA, FlashInfer checkout, or installed project dependencies are required.
"""

import argparse
import ast
from email.parser import Parser
from pathlib import Path, PurePosixPath
import re
import zipfile

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = {
    "pcie_comm/comm/runtime/ipc.py",
    "pcie_comm/comm/runtime/lifecycle.py",
    "pcie_comm/comm/runtime/topology.py",
    "pcie_comm/comm/runtime/constants.py",
    "pcie_comm/comm/tuning_data.py",
    "pcie_comm/comm/tuning/__init__.py",
    "pcie_comm/comm/tuning/envelope.py",
    "pcie_comm/comm/tuning/crossover.py",
    "pcie_comm/comm/tuning/profiler.py",
    "pcie_comm/comm/tuning/state.py",
    "pcie_comm/comm/pcie_ipc_ar.py",
    "pcie_comm/comm/pcie_ipc_policy.py",
    "pcie_comm/comm/pcie_ipc_topology.py",
    "pcie_comm/comm/pcie_ipc_tuning.py",
    "pcie_comm/comm/pcie_ipc_pipeline.py",
    "pcie_comm/csrc/pcie_ipc_pipeline.cu",
    "pcie_comm/comm/pcie_ipc_lossless.py",
    "pcie_comm/csrc/pcie_ipc_lossless_ce.cu",
    "pcie_comm/comm/pcie_ipc_ag.py",
    "pcie_comm/comm/pcie_ipc_ag_policy.py",
    "pcie_comm/comm/pcie_ipc_rs.py",
    "pcie_comm/comm/pcie_ipc_rs_policy.py",
    "pcie_comm/comm/_ag_rs/module.py",
    "pcie_comm/comm/_ag_rs/workspace.py",
    "pcie_comm/comm/_ag_rs/tuning.py",
    "pcie_comm/comm/_ag_rs/topology.py",
    "pcie_comm/jit/core.py",
    "pcie_comm/jit/comm.py",
    "pcie_comm/integrations/__init__.py",
    "pcie_comm/integrations/vllm.py",
    "pcie_comm/csrc/tvm_ffi_utils.h",
    "pcie_comm/csrc/timing.cu",
    *(
        f"pcie_comm/csrc/pcie_ipc_{op}.cu"
        for op in ("all_reduce", "all_gather", "reduce_scatter")
    ),
    *(
        f"pcie_comm/include/pcie_comm/comm/pcie_ipc_{part}.cuh"
        for part in (
            "all_reduce",
            "all_gather",
            "reduce_scatter",
            "common",
            "grant",
            "partition",
            "ce_ring",
            "ce_memop",
            "ce_sm120",
            "lossless_codec",
            "lossless_pooled",
            "lossless_push",
            "lossless_islands",
            "lossless_narrow",
        )
    ),
}


def check_sources(files):
    errors = [
        f"Missing packaged source: {name}" for name in sorted(REQUIRED - files.keys())
    ]
    for name, text in files.items():
        if not name.startswith("pcie_comm/"):
            continue
        if "include/flashinfer/" in name:
            errors.append(f"Upstream include directory still shipped: {name}")
        if name.endswith(".py"):
            for node in ast.walk(ast.parse(text, filename=name)):
                modules = (
                    [alias.name for alias in node.names]
                    if isinstance(node, ast.Import)
                    else (
                        [node.module or ""]
                        if isinstance(node, ast.ImportFrom) and not node.level
                        else []
                    )
                )
                if any(
                    module.split(".")[0].startswith("flashinfer") for module in modules
                ):
                    errors.append(f"FlashInfer import: {name}:{node.lineno}")
        elif name.endswith((".cu", ".cuh", ".h")):
            code = re.sub(r"/\*.*?\*/|//[^\n]*", "", text, flags=re.S)
            if re.search(r"\bflashinfer\b|\bFLASHINFER_\w+", code):
                errors.append(f"Upstream C++ dependency/namespace/macro: {name}")
            for delimiter, include in re.findall(
                r'^\s*#\s*include\s*([<"])([^>"\n]+)[>"]', code, re.M
            ):
                # TVM FFI/DLPack and CUDA are external dependencies. All our
                # own includes must resolve from the package, including peers.
                if include.startswith(("tvm/", "dlpack/")):
                    continue
                if delimiter == '"' or include.startswith("pcie_comm/"):
                    candidates = (
                        str(PurePosixPath(name).parent / include),
                        f"pcie_comm/include/{include}",
                        f"pcie_comm/csrc/{include}",
                    )
                    if not any(candidate in files for candidate in candidates):
                        errors.append(f"Unresolved local include: {name}: {include}")
    if errors:
        raise ValueError("\n".join(errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path)
    args = parser.parse_args()
    if args.wheel:
        with zipfile.ZipFile(args.wheel) as archive:
            files = {
                name: archive.read(name).decode()
                for name in archive.namelist()
                if name.endswith((".py", ".cu", ".cuh", ".h"))
            }
            metadata_name = next(
                name
                for name in archive.namelist()
                if name.endswith(".dist-info/METADATA")
            )
            metadata = Parser().parsestr(archive.read(metadata_name).decode())
            if any(
                "flashinfer" in req.lower()
                for req in metadata.get_all("Requires-Dist", [])
            ):
                raise SystemExit("Wheel still declares a FlashInfer dependency")
            if not any(
                name.startswith("pcie_comm/_deepjit_cache.")
                and name.endswith((".so", ".pyd"))
                for name in archive.namelist()
            ):
                raise SystemExit("Wheel is missing its native cache extension")
    else:
        files = {
            str(path.relative_to(ROOT)): path.read_text()
            for path in (ROOT / "pcie_comm").rglob("*")
            if path.suffix in (".py", ".cu", ".cuh", ".h")
        }
    check_sources(files)
    print(f"Standalone source check passed: {args.wheel or ROOT}")


if __name__ == "__main__":
    main()
