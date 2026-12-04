#!/bin/bash --login

#SBATCH --job-name=e003-cpu-baselines

#SBATCH --account=YOUR_CPU_ACCOUNT

#SBATCH --partition=longrun

#SBATCH --nodes=1

#SBATCH --ntasks=1

#SBATCH --cpus-per-task=32

#SBATCH --mem=64G

#SBATCH --time=4-12:00:00

#SBATCH --signal=B:USR1@600

#SBATCH --output=cpu-baselines-e003-%j.out

#SBATCH --error=cpu-baselines-e003-%j.err



set -euo pipefail



RUN_DIR="/path/to/aptwinRL"

CPU_VENV="/path/to/cpu-venv"



cd "$RUN_DIR"



module --force purge

module load python-pytorch/2.13



source "$CPU_VENV/bin/activate"



export PYTHONNOUSERSITE=1

unset PYTHONPATH



export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"



# Deliberately clear only the old allocation stop flag.

# Do NOT remove any checkpoint or result files.

rm -f "$RUN_DIR/e003_work/allocation_stop.request"



checkpoint_stop() {

    echo "[WARNING] Slurm stop signal received; requesting checkpoint-safe CPU stop."

    touch "$RUN_DIR/e003_work/allocation_stop.request"

}



trap checkpoint_stop USR1 TERM



python -u "$RUN_DIR/resume_e003_cpu_baselines.py" &



PID=$!



while kill -0 "$PID" 2>/dev/null; do

    sleep 5

done



if wait "$PID"; then

    RC=0

else

    RC=$?

fi



echo "[INFO] CPU-baseline continuation exit code: $RC"



exit "$RC"

