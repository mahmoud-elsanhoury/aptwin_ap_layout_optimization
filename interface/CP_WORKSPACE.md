# Positioning and AP Removal: Experiment Setup

Use Python 3.12 and the dependencies in `ap_sensitivity_analysis/requirements-full.txt`. Use the public training/validation supplement for setup. For exact experiment replay, see [data availability](../provenance/REPRODUCTION_REQUIREMENTS.md) before attempting the complete setup.

## Development data

From the experiment source root, prepare a new workspace:

```sh
python3 -B interface/prepare_cp_workspace.py ../aptwin-analysis-workspace --inputs /path/to/aptwin_training_validation_inputs.zip
```

This utility checks the public archive and member digests and the unchanged CP1 input checksums. It does not restore held-out measurements. The destination must not exist.

With NumPy and pandas installed, verify data loading:

```sh
cd ../aptwin-analysis-workspace
PYTHONPATH="$PWD/ap_sensitivity_analysis" python3 -B -c 'from pathlib import Path; from positioning.data_preparation import prepare_measured_geometry; d=prepare_measured_geometry(Path.cwd()); print(len(d.train_rps),len(d.val_rps))'
```

Expected: 719 training and 127 validation RPs. In PowerShell, set `$env:PYTHONPATH = Join-Path (Get-Location) 'ap_sensitivity_analysis'` before running the Python command.

## Evaluation inputs

The positioning and AP removal evaluations require:

- Six official-test measurement CSVs at the paths specified in [data acquisition](../ap_sensitivity_analysis/DATA_ACQUISITION.md).
- Three processed-feature and prediction CSVs specified in [evaluation inputs](../provenance/POSITIONING_REPLAY_INPUTS.md).
- The positioning reference database and configuration outputs in `cp1_positioning_method_selection.zip`.
- The relevant experiment result and input records in `cp2_positioning_fidelity.zip` through `cp5_pairwise_ap_removal.zip`.

Use the [supplementary material index](../provenance/positioning_supplements/README.md) to verify and extract the archives into a new directory. Copy the verified `ap_sensitivity_analysis/outputs/` files into the prepared experiment workspace at the same relative paths, accepting existing files only when their checksums match. Verify all additional data against the experiment manifests. Other analyses may require row-level features, AP availability records and model inputs.

## Run an evaluation

For each analysis, use a separate copy of the complete experiment workspace. Move only that analysis's result directory aside before execution; keep its reference inputs and earlier results unchanged. From `ap_sensitivity_analysis/`, run the applicable entry point:

```sh
python -B experiments/run_cp2_positioning_fidelity.py
python -B experiments/run_cp3_single_ap_sensitivity.py
python -B experiments/run_cp4_geometry_vs_wall_context.py
python -B experiments/run_cp5_pairwise_ap_removal.py
```

Run each command in its corresponding separate copy. Individual and pairwise AP removal reproduced exactly with Python 3.12.0, NumPy 2.2.6, pandas 2.2.3 and SciPy 1.17.1 on Windows 11. The baseline-coordinate check may reject results from other numerical environments. Keep this check unchanged.

The companion repository provides `data/build_dataset.py` and `floorplan_images/build_wall_features.py` for new preprocessing. These scripts can generate both development and test features; preserve the data roles and do not use test features for model or layout selection. Full independent preprocessing has not been verified using this distribution.

See the [evaluation report](../provenance/AP_REMOVAL_REPRODUCTION_REPORT.md) for numerical comparisons and tested environments.
