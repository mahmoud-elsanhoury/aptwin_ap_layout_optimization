# Joint Access Point Layout Optimization

This module uses AP-Twin to evaluate joint AP layouts for RSS, RTT and hybrid indoor positioning across six environments. The radio prediction model uses 19 geometry and floorplan features that can be computed at virtual AP coordinates without measured LOS annotations. Shared five-seed RSS/RTT regression ensembles and environment-specific joint availability classifiers provide the radio inputs.

## Optimization methods

The study compares exhaustive one-swap relocation, deterministic local search, random search, maskable proximal policy optimization (PPO) and exact joint enumeration where tractable. The executed search uses a fixed scorer-request budget; it is not an equal-wall-time comparison. Final evaluation uses the development-selected representative layout for each method and environment–modality combination.

## Notebooks

| Notebook | Purpose |
|---|---|
| `e003_layout_optimization.ipynb` | Joint optimization implementation |
| `e003_layout_optimization_saved_outputs.ipynb` | Executed implementation and outputs |
| `e003_validation_results_and_layout_selection.ipynb` | Development results and layout selection |
| `e003_held_out_positioning.ipynb` | Held-out positioning evaluation |
| `e003_radio_prediction_evaluation.ipynb` | RSS and RTT prediction evaluation |
| `e003_companion_model_comparison.ipynb` | Diagnostic comparison with the companion AP-Twin model |

## Results and models

| Directory | Contents |
|---|---|
| `e003_outputs/models/` | Trained radio prediction models and validation metrics |
| `e003_outputs/prepared/` | Candidate coordinates and development domains |
| `e003_outputs/results/` | Optimization result records |
| `e003_outputs/layout_search_records/` | Experiment settings and execution records |
| `e003_validation_results/` | Development comparisons and selected layouts |
| `e003_held_out_results/` | Held-out positioning results |
| `e003_radio_prediction_evaluation/` | Radio prediction accuracy |
| `e003_companion_model_comparison/` | Companion-model comparison |
| `e003_protocol/` | Experimental specifications |

## Reproduce the evaluations

See the [data and execution interface](../interface/README.md) for the required input bundles and notebook order, and the [compute environment](../environments/E003_PORTABLE_EXECUTION.md) for software and resource requirements. Execute in a separate workspace to preserve the supplied results. Configure the Slurm examples for the target compute site. The notebook listings accompany the results. Checksum-validated execution requires the exact experiment notebook sources and inputs; see [data availability](../provenance/REPRODUCTION_REQUIREMENTS.md).

The recorded fixed-request configuration is in `e003_outputs/layout_search_records/cpu_fixed_work_v1/fixed_scorer_request_budget.json`. The held-out results compare predicted performance at selected layouts with AP-Twin at the original AP coordinates; measured-original scores provide a separate reference. They do not measure performance after physically moving APs. Do not use held-out outcomes to tune models or select layouts.
