# Positioning and Relocation: Reproduction Results

Verification date: 2026-12-01

## Reproduction checks performed 

- Nine publication-specific tests passed.
- The analysis figure and table builder regenerated eight PDF figures, eight PNG figures, five CSV/LaTeX tables and eight figure source-data CSVs. All five numerical tables and eight figure-data CSVs matched exactly as parsed pandas dataframes with round-trip float parsing. Figure binary and visual equivalence were not assessed.
- CP8 official-test evaluation was run from the saved positioning estimates and 276-RP comparison population, with the five reference CSVs retained for comparison. All result file hashes and the population-freeze checks passed. All five regenerated CSVs matched exactly as parsed dataframes: test_metrics_by_condition_per_seed (66 rows), test_comparisons_multiseed (18), test_metrics_model_multiseed (12), test_positioning_failures (0), test_comparisons_per_seed (90). No new radio predictions, model fitting, AP selection, or physical relocation were performed.
- Verification used the available Linux environment (numpy 2.3.5, pandas 2.2.3, matplotlib 3.10.8), not an exact reconstruction of the recorded Windows environment.

## Scope

These checks reproduce analysis assets and the single-AP evaluation from saved positioning estimates. They do not repeat radio inference, model training, layout selection or physical relocation. For the positioning and AP removal evaluations, see the [reproduction report](AP_REMOVAL_REPRODUCTION_REPORT.md).
