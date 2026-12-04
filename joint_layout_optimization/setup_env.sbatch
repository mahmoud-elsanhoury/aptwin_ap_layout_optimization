#!/bin/bash --login
#SBATCH --job-name=aptwinrl-env
#SBATCH --account=YOUR_GPU_ACCOUNT
#SBATCH --partition=gputest
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:gh200:1
#SBATCH --time=00:15:00
#SBATCH --output=setup-env-%j.out
#SBATCH --error=setup-env-%j.err

set -euo pipefail

RUN_DIR="/path/to/aptwinRL"
VENV="/path/to/gpu-venv"
REQ="$RUN_DIR/requirements_e003_aptwinrl.txt"
KERNEL_NAME="e003-aptwinrl"

cd "$RUN_DIR"

echo "[INFO] Host: $(hostname)"
echo "[INFO] Architecture: $(uname -m)"

if [[ "$(uname -m)" != "aarch64" ]]; then
    echo "[ERROR] GH200 environment setup requires aarch64." >&2
    exit 64
fi

module --force purge
module load python-pytorch/2.13

export PYTHONNOUSERSITE=1
unset PYTHONPATH

if [[ ! -f "$REQ" ]]; then
    echo "[ERROR] Missing requirements file: $REQ" >&2
    exit 64
fi

echo "[RUN] Rebuilding clean AP-Twin RL virtual environment..."
rm -rf "$VENV"
python3 -m venv --system-site-packages "$VENV"

PYTHON="$VENV/bin/python"

"$PYTHON" -m pip install --no-cache-dir -r "$REQ"

# Keep the notebook kernel inside the project venv rather than ~/.local.
rm -rf "$VENV/share/jupyter/kernels/$KERNEL_NAME"
"$PYTHON" -m ipykernel install \
    --prefix "$VENV" \
    --name "$KERNEL_NAME" \
    --display-name "E003 AP-Twin RL (Roihu GH200)"

echo "[CHECK] Verifying scientific/runtime imports and CUDA..."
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
assert torch.cuda.device_count() >= 1, "No GH200 CUDA device visible"

print("ENVIRONMENT OK")
print("Architecture:", platform.machine())
print("Python environment imports: OK")
print("Torch:", torch.__version__)
print("CUDA:", torch.cuda.is_available())
print("Visible GPUs:", torch.cuda.device_count())
print("GPU 0:", torch.cuda.get_device_name(0))
print("Gymnasium:", gymnasium.__version__)
print("Stable-Baselines3:", stable_baselines3.__version__)
print("SB3-Contrib:", sb3_contrib.__version__)
PY

KERNEL_JSON="$VENV/share/jupyter/kernels/$KERNEL_NAME/kernel.json"
if [[ ! -f "$KERNEL_JSON" ]]; then
    echo "[ERROR] Kernel registration failed: $KERNEL_JSON" >&2
    exit 64
fi

echo "[OK] Kernel registered: $KERNEL_JSON"
echo "[OK] E003 AP-Twin RL Roihu environment is ready."
