# Positioning, AP Sensitivity and Single-AP Relocation

This module evaluates AP-Twin predictions as inputs to RSS fingerprinting, RTT multilateration and hybrid positioning. It compares AP removal decisions using measured and predicted radio data, examines geometry and floorplan feature representations, and evaluates sensitivity-guided single-AP relocation and link availability.

## Inspect results and regenerate analysis figures

The included numerical tables and figure source data are sufficient for regenerating the accompanying analysis figures without downloading measurement data or retraining models.

From this directory:

```sh
python -m venv .venv
.venv/bin/python -m pip install -r requirements-fast.txt
.venv/bin/python -B scripts/test_publication_assets.py -v
.venv/bin/python -B scripts/build_publication_assets.py
```

On Windows, replace `.venv/bin/python` with `.venv\Scripts\python`. Run the figure builder in a separate working copy if you wish to retain the supplied files unchanged. Figures and tables are written to `paper/figures/` and `paper/tables/`. This figure collection illustrates the positioning and sensitivity analyses; the journal figure collection is not included here.

## Reproduce the experiments

Obtain the [source datasets](DATA_ACQUISITION.md), install `requirements-full.txt` and follow the [experiment workspace guide](../interface/CP_WORKSPACE.md). The experiment configurations specify the input population, models, seeds, positioning parameters and evaluation rules. The supplementary materials contain additional inputs and results required by the individual experiments.

| Analysis | Entry point |
|---|---|
| Positioning method selection | `experiments/run_cp1_positioning_selection.py` |
| Positioning fidelity | `experiments/run_cp2_positioning_fidelity.py` |
| Individual AP removal | `experiments/run_cp3_single_ap_sensitivity.py` |
| Feature ablation | `experiments/run_cp4_geometry_vs_wall_context.py` |
| Pairwise AP removal | `experiments/run_cp5_pairwise_ap_removal.py` |
| Unseen AP model validation | `experiments/run_cp6_unseen_ap_validation.py` |
| Radio map synthesis | `experiments/run_cp7_heldout_ap_rss_map_synthesis.py` |
| Relocation-compatible model validation | `experiments/run_cp8a_relocation_compatible_validation.py` |
| Single-AP relocation | `experiments/run_cp8_relocation_validation_selection.py`, `run_cp8_relocation_robustness.py`, `run_cp8_relocation_official_test_evaluation.py` |
| Link availability | `experiments/run_cp10_floorplan_link_availability.py` |
| Link-aware relocation assessment | `experiments/run_cp11_link_aware_relocation.py` |

The entry points require their respective inputs; the repository alone does not provide every dependency. See [reproducibility status](REPRODUCIBILITY_STATUS.md) for experiment-specific requirements.

## Contents

`positioning/`, `planning/` and `availability/` contain the numerical methods. `experiments/` contains the entry points; `config/` specifies their experimental settings. `canonical/` contains numerical results and plotting inputs, `paper/` contains analysis figures and tables, and `evidence/` indexes the results. `tests/` contains scientific checks; `data/` and `protocols/` document data acquisition and methodology.

## Interpretation

Measured and predicted positioning results are compared under the specified test protocols. Link-availability and residual simulations quantify conditional model-based robustness; they do not establish physical relocation performance or generalization to unseen buildings. The source datasets are CC BY 4.0; see [attribution](NOTICE.md) and the [software licence](../LICENSE).
