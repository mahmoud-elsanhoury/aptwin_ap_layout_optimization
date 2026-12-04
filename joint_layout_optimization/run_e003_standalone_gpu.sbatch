#!/bin/bash --login
#SBATCH --job-name=e003-standalone-gh200x4
#SBATCH --account=YOUR_GPU_ACCOUNT
#SBATCH --partition=gpumedium
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=288
#SBATCH --gres=gpu:gh200:4
#SBATCH --time=36:00:00
#SBATCH --signal=B:USR1@600
#SBATCH --output=slurm-e003-%j.out
#SBATCH --error=slurm-e003-%j.err

set -euo pipefail

RUN_DIR="/path/to/aptwinRL"
VENV="/path/to/gpu-venv"
PYTHON="$VENV/bin/python"
KERNEL_NAME="e003-aptwinrl"

NOTEBOOK="$RUN_DIR/E003_RL_ROIHU_SELF_CONTAINED.ipynb"
EXECUTED="$RUN_DIR/E003_RL_ROIHU_SELF_CONTAINED_EXECUTED.ipynb"
DATA_BUNDLE="$RUN_DIR/e003_data.zip"
REQUIREMENTS="$RUN_DIR/requirements_e003_aptwinrl.txt"

WORK_DIR="$RUN_DIR/e003_work"
STOP_FILE="$WORK_DIR/allocation_stop.request"

# Frozen, previously verified development-bundle identity.
EXPECTED_DATA_SHA256="ddb7deeb63aa3c063dc1adc8b1287aff7e6afe8b164215bfdbca87da747f5fc3"

cd "$RUN_DIR"

echo "[INFO] Job ID: ${SLURM_JOB_ID:-unknown}"
echo "[INFO] Host: $(hostname)"
echo "[INFO] Run directory: $RUN_DIR"
echo "[INFO] Architecture: $(uname -m)"

if [[ "$(uname -m)" != "aarch64" ]]; then
    echo "[ERROR] Production E003 requires aarch64 GH200 nodes." >&2
    exit 64
fi

module --force purge
module load python-pytorch/2.13

export PYTHONNOUSERSITE=1
unset PYTHONPATH

# Make the project-local kernelspec visible to nbclient.
export JUPYTER_PATH="$VENV/share/jupyter${JUPYTER_PATH:+:$JUPYTER_PATH}"

for required in "$PYTHON" "$NOTEBOOK" "$DATA_BUNDLE" "$REQUIREMENTS"; do
    if [[ ! -e "$required" ]]; then
        echo "[ERROR] Required runtime item missing: $required" >&2
        exit 64
    fi
done

KERNEL_JSON="$VENV/share/jupyter/kernels/$KERNEL_NAME/kernel.json"
if [[ ! -f "$KERNEL_JSON" ]]; then
    echo "[ERROR] AP-Twin Jupyter kernel is missing: $KERNEL_JSON" >&2
    echo "[ERROR] Run setup_env.sbatch successfully before production." >&2
    exit 64
fi

actual_data_sha256="$(sha256sum "$DATA_BUNDLE" | awk '{print $1}')"
if [[ "$actual_data_sha256" != "$EXPECTED_DATA_SHA256" ]]; then
    echo "[ERROR] e003_data.zip SHA-256 mismatch." >&2
    echo "[ERROR] Expected: $EXPECTED_DATA_SHA256" >&2
    echo "[ERROR] Actual:   $actual_data_sha256" >&2
    exit 64
fi
echo "[OK] e003_data.zip integrity verified."

echo "[CHECK] Verifying four-GPU CUDA runtime and all required imports..."
"$PYTHON" - <<'PY'
import platform
import torch
import numpy
import pandas
import scipy
import sklearn
import xgboost
import shapely
import gymnasium
import stable_baselines3
import sb3_contrib
import nbformat
import nbclient
import ipykernel
import IPython

assert platform.machine() == "aarch64", platform.machine()
assert torch.cuda.is_available(), "CUDA is not available"
assert torch.cuda.device_count() >= 4, (
    f"Expected at least 4 visible GPUs, found {torch.cuda.device_count()}"
)

print("RUNTIME PREFLIGHT OK")
print("Torch:", torch.__version__)
print("CUDA:", torch.cuda.is_available())
print("Visible GPUs:", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
print("Gymnasium:", gymnasium.__version__)
print("Stable-Baselines3:", stable_baselines3.__version__)
print("SB3-Contrib:", sb3_contrib.__version__)
PY

mkdir -p "$WORK_DIR"

# A fresh submission must not inherit an old wall-time stop request.
if [[ -f "$STOP_FILE" ]]; then
    echo "[WARNING] Removing stale allocation stop request before this submission."
    rm -f "$STOP_FILE"
fi

request_checkpoint_stop() {
    echo "[WARNING] Slurm stop signal received; requesting checkpoint-safe notebook stop."
    mkdir -p "$WORK_DIR"
    touch "$STOP_FILE"
}

trap request_checkpoint_stop USR1 TERM

echo "[RUN] Executing notebook with kernel: $KERNEL_NAME"
echo "[RUN] Executed copy: $EXECUTED"

"$PYTHON" -u - <<'PY' &
from pathlib import Path
import sys
import nbformat
from nbclient import NotebookClient

run_dir = Path("/path/to/aptwinRL")
source = run_dir / "E003_RL_ROIHU_SELF_CONTAINED.ipynb"
executed = run_dir / "E003_RL_ROIHU_SELF_CONTAINED_EXECUTED.ipynb"

notebook = nbformat.read(source, as_version=4)
nbformat.write(notebook, executed)

client = NotebookClient(
    notebook,
    timeout=None,
    kernel_name="e003-aptwinrl",
    resources={"metadata": {"path": str(run_dir)}},
)

with client.setup_kernel():
    total = len(notebook.cells)
    for index, cell in enumerate(notebook.cells):
        if cell.get("cell_type") != "code":
            continue
        print(f"[RUN] Notebook code cell {index + 1}/{total}", flush=True)
        try:
            client.execute_cell(cell, index)
        finally:
            # Preserve all execution evidence even if a later cell fails.
            nbformat.write(notebook, executed)

print("[OK] Notebook execution completed.", flush=True)
PY

NOTEBOOK_PID=$!
echo "[INFO] Notebook executor PID: $NOTEBOOK_PID"

# wait(1) can be interrupted by USR1. Keep waiting after the trap has
# created allocation_stop.request so the notebook can checkpoint safely.
rc=0
while true; do
    set +e
    wait "$NOTEBOOK_PID"
    rc=$?
    set -e

    if kill -0 "$NOTEBOOK_PID" 2>/dev/null; then
        echo "[INFO] Notebook is still running after signal handling; continuing to wait."
        continue
    fi
    break
done

if [[ "$rc" -ne 0 ]]; then
    echo "[ERROR] Notebook executor exited with status $rc." >&2
    echo "[ERROR] Inspect $EXECUTED and slurm-e003-${SLURM_JOB_ID}.err" >&2
    exit "$rc"
fi

echo "[OK] E003 notebook executor finished successfully."
echo "[SAVED] $EXECUTED"

if [[ -f "$STOP_FILE" ]]; then
    echo "[WARNING] allocation_stop.request exists; inspect the notebook summary for partial/checkpointed state."
else
    echo "[OK] No allocation stop request remains."
fi
