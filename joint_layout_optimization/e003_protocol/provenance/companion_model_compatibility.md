# E003 AP-Twin model compatibility check

Status: `FALLBACK_XGBOOST_RECONSTRUCTION_REQUIRED`

Date: 2026-09-07

## Direct-reuse result

The original AP-Twin paper identifies `XGB_WALL_CONTEXT` as the winning shared AP–RP point-prediction family across six environments. Its training recipe, feature construction, split definition, fixed seeds, validation/test prediction records, metric tables, and published paper are recoverable.

The final shared production booster is not recoverable. A complete serialized-model inventory found only the two preprocessing scalers outside AP-specific sensitivity outputs. All preserved XGBoost boosters under CP6, CP8A, CP10, and CP11 are named and trained for a held-out environment/AP identity; they are not the shared companion study production model and cannot be assigned to arbitrary relocated AP slots.

Direct reconstruction of the original feature interface is also unsuitable for E003 arbitrary coordinates. companion study's shared `XGB_WALL_CONTEXT` input contains `LOS_flag`, parsed from each raw row's `LOS APs` annotation by membership of `AP_id_raw`, and `LOS_known`, which records whether that source column exists. Thus `LOS_flag` is measured/annotated and AP-identity-dependent; `LOS_known` is source metadata. Neither is computed from the vector floorplan. The floorplan machinery does compute wall crossings and `obstructed_path`, but those are distinct inputs in the original model and are not established substitutes for the raw LOS fields. The verified CP8A relocation code explicitly removes both raw LOS inputs and deterministically generates the remaining 19 geometry, obstruction, and endpoint-context features from AP/RP coordinates and the vector floorplan.

Therefore the relocation-compatible reconstruction applies. E003 reconstructs only the established shared XGBoost wall-context RSS/RTT family, with the original pooled six-environment role semantics, fixed seeds, hyperparameters, validation early stopping, saved best iteration, and arithmetic five-seed production ensemble, using the specified 19-feature relocation-compatible interface. It does not rerun model selection or train any discarded family.

The code-level proof is recorded in `companion_feature_compatibility.md`.

## Reproduction boundary

companion study's headline geometry- and row-level scenario-macro values were computed on official test RPs. Those samples remain protected in E003. Before the pre-final freeze, the notebook may show the published values and compare the reconstructed model only with permitted development/validation references. Current-model comparison on the companion study test population is deferred until evaluation after layout selection and cannot influence fitting, RL, layout selection, stopping, rescue, or adaptation.

No arbitrary numerical tolerance is introduced. Role, feature, metric, seed-aggregation, best-iteration, or provenance mismatch blocks progression; numerical differences are displayed and retained.

## Availability result

CP10/CP11 provide the scientifically compatible 19-feature arbitrary-coordinate generator and the four joint states `neither`, `RSS_only`, `RTT_only`, and `both`. Their existing saved classifiers are AP-held-out artifacts and are not reused as slot models. E003 retains the specified minimum solution: fit one identity-neutral five-seed CP11-style joint-availability ensemble within each environment from development evidence only, use the unique maximum of the mean probability vector, preserve semantic ties as unresolved, and never inherit an original AP's measured mask at a virtual coordinate.

This is the same common availability component for the origin, one-swap reference, random search, local search, tractable exact search, and Maskable PPO.
