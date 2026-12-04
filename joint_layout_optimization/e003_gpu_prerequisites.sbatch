#!/bin/bash --login

#SBATCH --job-name=e003-preppo

#SBATCH --account=YOUR_GPU_ACCOUNT

#SBATCH --partition=gpumedium

#SBATCH --nodes=1

#SBATCH --ntasks=1

#SBATCH --cpus-per-task=288

#SBATCH --gres=gpu:gh200:4

#SBATCH --time=04:00:00

#SBATCH --output=preflight-e003-%j.out

#SBATCH --error=preflight-e003-%j.err



set -euo pipefail



RUN_DIR="/path/to/aptwinRL"

VENV="/path/to/gpu-venv"



cd "$RUN_DIR"



module --force purge

module load python-pytorch/2.13



export PYTHONNOUSERSITE=1

unset PYTHONPATH



export JUPYTER_PATH="$VENV/share/jupyter${JUPYTER_PATH:+:$JUPYTER_PATH}"



"$VENV/bin/python" - <<'PY'

from pathlib import Path

import copy

import re

import sys



import nbformat

import torch

from nbclient import NotebookClient



RUN_DIR = Path("/path/to/aptwinRL")



SOURCE = RUN_DIR / "E003_RL_ROIHU_SELF_CONTAINED.ipynb"

EXECUTED = RUN_DIR / "E003_PREPPO_PREFLIGHT_EXECUTED.ipynb"



print("=" * 70)

print("E003 PRE-PPO VALIDATION")

print("=" * 70)



print("Architecture / CUDA check")

print("Torch:", torch.__version__)

print("CUDA:", torch.cuda.is_available())

print("Visible GPUs:", torch.cuda.device_count())



if not torch.cuda.is_available():

    raise RuntimeError("CUDA is unavailable")



if torch.cuda.device_count() != 4:

    raise RuntimeError(

        f"Expected exactly 4 visible GH200 GPUs; found {torch.cuda.device_count()}"

    )



for i in range(torch.cuda.device_count()):

    print(f"GPU {i}: {torch.cuda.get_device_name(i)}")



nb = nbformat.read(SOURCE, as_version=4)



section17_pattern = re.compile(

    r"(?mi)^\s*#+\s*Section\s+17\b"

)



section17_indices = [

    i

    for i, cell in enumerate(nb.cells)

    if section17_pattern.search(cell.source or "")

]



if len(section17_indices) != 1:

    raise RuntimeError(

        "Could not identify exactly one Section 17 heading. "

        f"Found indices: {section17_indices}"

    )



stop_index = section17_indices[0]



print(f"Section 17 begins at notebook cell index {stop_index}")

print("Executing everything BEFORE Section 17.")

print("PPO production campaign will NOT be started by this preflight.")



preflight = copy.deepcopy(nb)

preflight.cells = preflight.cells[:stop_index]



client = NotebookClient(

    preflight,

    timeout=None,

    kernel_name="e003-aptwinrl",

    resources={

        "metadata": {

            "path": str(RUN_DIR)

        }

    },

    allow_errors=False,

)



try:

    client.execute()

except Exception:

    nbformat.write(preflight, EXECUTED)

    print(

        f"[FAILED] Partial executed notebook saved to {EXECUTED}",

        file=sys.stderr,

    )

    raise



nbformat.write(preflight, EXECUTED)



print()

print("=" * 70)

print("PRE-PPO VALIDATION PASSED")

print("ALL NOTEBOOK CELLS BEFORE SECTION 17 EXECUTED SUCCESSFULLY")

print("SECTION 17 PPO CAMPAIGN WAS NOT STARTED")

print("=" * 70)

PY

