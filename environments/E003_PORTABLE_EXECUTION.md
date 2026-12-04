# Joint Optimization: Compute Environment

The evaluation notebooks reproduce results from saved models, selected layouts and supplementary inputs. See the [execution interface](../interface/README.md) and [numerical evaluation report](../provenance/E003_REPRODUCTION_REPORT.md).

## Software and resources

- Python 3.12 with the versions specified in `joint_layout_optimization/requirements_e003_aptwinrl.txt`.
- Compatible PyTorch and CUDA installations for GPU model preparation and training. PyTorch is not installed by that requirements file.
- Matplotlib for the evaluation notebooks.
- A registered Jupyter kernel and a compute allocation appropriate for the workload.

The Slurm templates must be configured for the local account, partition, environment and resources before submission. The model preparation notebook was designed for an aarch64 environment with four CUDA devices; the executed fixed-budget optimization used CPU PPO. The runtime environment record is `joint_layout_optimization/e003_outputs/environment/RESOLVED_ENVIRONMENT_gh200_aarch64_cuda.json`.

## New experiments

A fresh execution requires the complete experiment source and development input bundle. See [data availability](../provenance/REPRODUCTION_REQUIREMENTS.md). The preparation utility `tools/prepare_e003_fresh_campaign.py` is supplied with the exact experiment source, not this distribution. It prepares a new workspace without official-test inputs or previous optimization results.

In a prepared workspace, the prerequisite helper can execute the implementation through Section 12 (model fitting, candidate predictions, feasibility checks and exhaustive one-swap search):

```sh
python run_e003_prerequisites.py --kernel e003-aptwinrl --execute
```

After successful prerequisite completion, the fixed-budget runner can use the recorded settings:

```sh
export E003_ORACLE_REQUEST_BUDGET=100000
export E003_EXACT_LAYOUT_LIMIT=100000
python -u resume_e003_cpu_fixedwork.py
```

Do not mix serial and parallel runners in the same workspace. Select layouts on development data and record the selection before opening official-test inputs. The fresh-workspace preparation and syntax checks have been tested, but a full fresh training/search run and portable Slurm submission have not been independently verified.
