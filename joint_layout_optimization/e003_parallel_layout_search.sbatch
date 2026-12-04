#!/bin/bash --login
#SBATCH --job-name=e003-arr
#SBATCH --account=YOUR_CPU_ACCOUNT
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=2-23:50:00
#SBATCH --array=10-64,70-102,104-120,122-190,196-215%16
#SBATCH --signal=B:USR1@600
#SBATCH --output=e003-array-%A_%a.out
#SBATCH --error=e003-array-%A_%a.err

set -euo pipefail

RUN_DIR="/path/to/aptwinRL"
CPU_VENV="/path/to/cpu-venv"
STOP_DIR="$RUN_DIR/e003_work/array_stop"
STOP_FILE="$STOP_DIR/${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.request"

cd "$RUN_DIR"

module --force purge
module load python-pytorch/2.13
source "$CPU_VENV/bin/activate"

export PYTHONNOUSERSITE=1
unset PYTHONPATH

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

export E003_ORACLE_REQUEST_BUDGET=100000
export E003_EXACT_LAYOUT_LIMIT=100000
export E003_ARRAY_STOP_FILE="$STOP_FILE"

mkdir -p "$STOP_DIR"
rm -f "$STOP_FILE"

checkpoint_stop() {
    echo "[WARNING] Slurm stop signal received; requesting checkpoint-safe stop for array task ${SLURM_ARRAY_TASK_ID}."
    touch "$STOP_FILE"
}
trap checkpoint_stop USR1 TERM

python -u "$RUN_DIR/e003_parallel_worker.py" &
PID=$!

while kill -0 "$PID" 2>/dev/null; do
    sleep 5
done

if wait "$PID"; then
    RC=0
else
    RC=$?
fi

echo "[INFO] Array task ${SLURM_ARRAY_TASK_ID} exit code: $RC"
exit "$RC"
