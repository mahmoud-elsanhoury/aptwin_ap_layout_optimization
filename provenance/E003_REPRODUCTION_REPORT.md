# Joint AP Layout Optimization: Numerical Reproduction

Verification date: 2026-12-01
Computational infrastructure: CSC Roihu

## Experimental integrity

- 407 original experimental files verified using SHA-256.
- Both main notebook source identities verified.
- 12 upstream AP-Twin file identities verified.
- 34 frozen development bundle members verified.
- 504 supplementary development artifacts restored.
- 18 supplementary official-test artifacts restored.
- Development and official-test workspaces restored separately.

## Numerical reproduction

| Evaluation component | Tables | Result |
|---|---:|---|
| Development evaluation | 11 | Exact numerical agreement |
| Official-test positioning | 4 | Agreement within numerical tolerance |
| Radio prediction diagnostics | 4 | Exact numerical agreement |
| Original AP-Twin comparison | 3 | Exact numerical agreement |
| Total | 22 | 18 exact, 4 within tolerance |

## Official-test numerical differences

Maximum absolute differences:

- Positioning RMSE: 1.8836088529e-6 m.
- RMSE improvement: 1.7115459641e-6 m.
- Percentage improvement: 5.836370827e-5 percentage points.

Selected layouts, seeds, development RMSE values, positioning
success and failure counts, and missing-value patterns matched
exactly.

All compared numerical values agreed when rounded to three
decimal places.

The initial exact-equality comparison failed for four positioning
tables. Subsequent comparison used absolute tolerances of
1e-5 m and 1e-3 percentage points.

These tolerances were proposed after the exact comparison failed.
The precise numerical cause was not isolated.

## Radio prediction accuracy

Scenario-macro five-model ensemble metrics:

| Component | RMSE | MAE | P95 absolute error |
|---|---:|---:|---:|
| RSS (dB) | 3.586432 | 2.859939 | 6.962241 |
| RTT (m) | 0.834959 | 0.624193 | 1.652975 |

All 2621 AP-RP prediction records matched numerically,
including individual seed and ensemble predictions.

## Scope and limitations

The original evaluation notebooks were executed using restored
experimental artifacts, trained models and frozen layouts.

Official-test prediction caches were regenerated.

No model retraining or repetition of the optimization campaign
was performed.

The original scientific files and archived results remain unchanged.

This verification establishes reproducibility of the evaluated
results from the preserved experimental artifacts. It does not
establish independent reproduction of model training or optimization.
Figure-level visual equivalence was not assessed.

## Scientific decision consistency

All 180 pairwise optimization-method comparisons retained
their original ordering before and after rounding.

The original and reproduced results agree on:

- One-swap improvement: 14/17 cases.
- Local search improvement: 14/17 cases.
- Random search improvement: 14/17 cases.
- PPO improvement: 12/17 cases.
- At least one method improved positioning: 16/17 cases.
- At least one joint method outperformed One-swap: 12/17 cases.
