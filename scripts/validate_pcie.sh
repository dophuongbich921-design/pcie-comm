#!/usr/bin/env bash
set -euo pipefail

# A compiler installed in conda needs its matching C++ runtime before torch
# loads a system libstdc++. Keep this scoped to the validation process tree.
if [[ -n "${CONDA_PREFIX:-}" ]]; then
  export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

if [[ "$(id -u)" == 0 ]]; then
  echo "Please run validation as a non-root user." >&2
  exit 1
fi

PYTHON_BIN="${PYTHON_BIN:-python}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "Python executable not found: $PYTHON_BIN" >&2
  exit 1
fi

cd "$(dirname "$0")/.."
rank_count="${NPROC_PER_NODE:-2}"
run_dir="$(mktemp -d /tmp/pcie-comm-validation.XXXXXX)"
export PCIE_COMM_JIT_CACHE_DIR="$run_dir/jit"
export PCIE_COMM_AUTOTUNE_DIR="$run_dir/autotune"
export PCIE_COMM_AUTOTUNE_TIMER="${PCIE_COMM_AUTOTUNE_TIMER:-cuda_event}"
export MAX_JOBS="${MAX_JOBS:-2}"

"$PYTHON_BIN" -m pytest -q
"$PYTHON_BIN" -m torch.distributed.run --standalone --nproc_per_node="$rank_count" \
  examples/validate_gpu.py --phase cold --results "$run_dir/results"
"$PYTHON_BIN" -m torch.distributed.run --standalone --nproc_per_node="$rank_count" \
  examples/validate_gpu.py --phase warm --results "$run_dir/results"

echo "Validation reports and cache directory: $run_dir"
