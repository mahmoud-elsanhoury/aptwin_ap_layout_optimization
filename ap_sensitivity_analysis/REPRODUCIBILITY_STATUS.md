# Reproducibility status

## Figure and table reproduction

Status: **complete and self-contained**.

- Canonical publication inputs are copied under `canonical/` with their
  original project-relative paths.
- `scripts/build_publication_assets.py` verifies every input byte count and
  SHA-256 before extraction.
- `scripts/test_publication_assets.py` protects representative mixed,
  unfavorable, and undefined results and confirms that no composite decision
  score is created.
- Eight vector PDF figures, eight 600 dpi PNG figures, five exact CSV tables,
  and five LaTeX tables regenerate from released inputs.
- The LaTeX tables compile in a two-column preview without overfull boxes.
- `paper/figure_table_index.csv` records source keys,
  transformations, captions, hashes, and sizes.

## Experiment reproduction

Status: **code- and protocol-supported, but not uniformly bitwise complete**.

| Scientific stage | Released support | Important limit |
|---|---|---|
| Positioning method selection | Source, configuration, tests, and canonical results | Requires legitimately obtained raw training data and processed geometry inputs. |
| Positioning and AP/AP-pair fidelity | Source, tests, and canonical official-test results | All four evaluations have been reproduced from saved predictions and measurements; see the linked report. Independent regeneration of all trained predictors has not been verified. |
| Held-out-AP and radio-map synthesis | Source, configurations, and tests | Full rerun retrains many fixed-seed models and requires parent-repository processed features. |
| Relocation-compatible validation and virtual relocation | Source, configurations, selected final protocols, canonical results, and tests | Heavy model checkpoints are excluded; coordinates remain virtual and conditional on the stated floorplan/link assumptions. |
| Availability modelling | Source, frozen configuration/protocol, canonical results, and tests | Full training comprised 1,360 fixed model runs; the invalid image branch is not promoted as canonical. |
| Link-aware relocation stress | Source, frozen configuration/protocol, canonical summaries, and tests | Monte Carlo outcomes are conditional model simulations, not independent physical experiments. |
| Physical validation | Readiness limitation only | No physical relocation measurements exist because the third-party environments and AP infrastructure were inaccessible. |

## Interpretation

- The defective published row-level table and row CDF are not released as
  canonical baselines.
- Corrected results remain canonical where an earlier artifact was superseded.
- Availability modelling and link-aware relocation remain
  validation-side/post-selection analyses.
- The mixed held-out relocation results remain distinct from later conditional simulations.
- Office remains unavailable for relocation because the measured AP-selection
  minimum was tied.

## Additional inputs

- raw third-party measurement files;
- trained XGBoost/CNN checkpoints and LAMS banks;
- Monte Carlo shards and per-repetition propagation files;
- training histories, debug outputs, smoke runs, raw logs, and aborted drafts;
- additional experiment records.

These inputs are not needed for the lightweight figure and table reproduction. See [experiment setup](../interface/CP_WORKSPACE.md) and the [reproduction report](../provenance/AP_REMOVAL_REPRODUCTION_REPORT.md) for the verified evaluation routes.
