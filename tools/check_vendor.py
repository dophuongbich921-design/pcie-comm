"""Inspect provenance; local edits to the independent PCIe fork are expected.

Use --strict-baseline only when auditing the recorded extraction itself.
"""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--strict-baseline", action="store_true")
args = parser.parse_args()
manifest = json.loads((root / "UPSTREAM.json").read_text())
modified = []
for name, entry in manifest["flashinfer"]["files"].items():
    if not (root / name).is_file():
        raise SystemExit(
            f"Missing source recorded in UPSTREAM.json: {name}; update its provenance entry if removed"
        )
    actual = hashlib.sha256((root / name).read_bytes()).hexdigest()
    if actual != entry["vendored_sha256"]:
        modified.append(name)
if modified:
    print("Locally maintained changes since the recorded port baseline:")
    print("\n".join(f"  {name}" for name in modified))
    if args.strict_baseline:
        raise SystemExit("Sources differ from the recorded baseline (--strict-baseline)")
if not (root / "third_party/DeepJIT/.git").exists():
    raise SystemExit("Initialize the cache backend with: git submodule update --init --recursive")
revision = subprocess.check_output(
    ["git", "-C", str(root / "third_party/DeepJIT"), "rev-parse", "HEAD"], text=True
).strip()
assert revision == manifest["deepjit"]["commit"]
dirty = subprocess.check_output(
    ["git", "-C", str(root / "third_party/DeepJIT"), "status", "--porcelain"], text=True
).strip()
assert not dirty, f"DeepJIT modified: {dirty}"
print(
    f"Checked {len(manifest['flashinfer']['files'])} source records ({len(modified)} locally edited) and unmodified DeepJIT {revision}"
)
