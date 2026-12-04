# E003 production AP-Twin and link-availability policy

This document records the initial experimental specification. The executed fixed-request budget and final evaluation scope are described in the joint optimization implementation guide.

## Component family

The upstream audit found no serialized shared production checkpoint for the original companion study winner. The preserved CP6/CP8A/CP10/CP11 boosters are AP-held-out artifacts and cannot be assigned to new AP slots. The original winner's `LOS_flag` is parsed from a raw per-row `LOS APs` annotation using the original AP identity, and `LOS_known` records source-column presence. Wall crossings and `obstructed_path` are geometrically derivable but are already separate model inputs; the original source does not establish them as LOS substitutes. The relocation implementation explicitly removes the two raw LOS fields and generates the remaining 19 features. Under the specified model construction, E003 reconstructs only the established XGBoost wall-context winning family through that specified relocation-compatible interface. It does not rerun model selection.

The production surrogate contains:

- five shared six-environment RSS conditional-magnitude XGBRegressors;
- five shared six-environment RTT conditional-magnitude XGBRegressors;
- within each environment, five four-state joint RSS/RTT availability XGBClassifiers.

Seeds are 11, 22, 33, 44, and 55. Models use the exact CP8A/CP11 19-feature order and established XGBoost settings: 700-tree ceiling, depth 6, learning rate 0.03, row/column subsampling 0.9, and 30-round early stopping. Magnitude uses squared error; availability uses grouped multinomial log loss. No AP identity, observed link mask, measured signal, measured LOS, or final-RP outcome is a feature.

RSS targets are arithmetic means over repetitions with finite RSS strictly greater than -200 dBm. RTT targets are arithmetic means in metres over repetitions with finite raw RTT strictly between zero and the 100000 mm missing sentinel. Availability uses CP11's four joint states and grouped counts at AP–RP identity level. A joint state is assigned structural zero probability only when the complete authorized development data prove it absent. If a state appears in validation but not fitting, the component cannot learn it and must fail its gate rather than smooth or invent support.

## Production fit and gate

For each magnitude and seed, pool the six environments, fit on subtrain identities, and early-stop on pooled validation identities, matching the original shared-model semantics. For each availability component and seed, fit within one environment on subtrain identities and early-stop on its validation identities. All coordinate-defined original APs participate; no AP is assigned a held-out slot. The saved booster through its best iteration is the production member. Validation does not enter gradient fitting and there is no post-selection refit. No input scaling is used.

The component is usable only if:

- feature reproduction and source/split hashes pass;
- all member outputs and probabilities are finite and normalized;
- the five-seed mean validation loss is strictly lower than the corresponding subtrain-derived constant/prevalence baseline: RMSE for each magnitude component and multiclass log loss for joint availability.

A failed component makes the affected environment–modality stratum unavailable. It is not replaced, regularized, clipped, or tuned after the gate. Hybrid is unavailable when either required magnitude component or the joint availability component is unavailable.

## Ensemble prediction

For a candidate AP coordinate and RP coordinate, compute the exact 19 features from the frozen vector floorplan. RSS and RTT magnitudes are the arithmetic means of the five corresponding member predictions. Every member and the mean must satisfy the inherited finite/physical rule; otherwise that modality link is omitted and logged.

Joint-state probabilities are arithmetic means of the five normalized probability vectors. The unique maximum selects the state. No 0.5 threshold or stochastic link sampling is used. If the maximum is exactly tied between states that imply different usable modalities, the AP–RP state is unresolved; affected scoring failures are retained. If tied states have identical modality semantics, their common semantics may be used while retaining the tie record.

State semantics:

| State | RSS | RTT |
|---|---|---|
| neither | omitted | omitted |
| RSS only | magnitude inserted | omitted |
| RTT only | omitted | magnitude inserted |
| both | magnitude inserted | magnitude inserted |

There is no imputation. The same candidate prediction cache, availability states, magnitude values, and invalid-event rules are used by RL, random search, local search, exact search, and controls.

## Identity neutrality and traceability

Layouts are unordered coordinate subsets. Candidate APs receive only canonical coordinate indices for serialization; no original AP label chooses a model. Stable AP ordering used by RTT is reconstructed from canonical coordinate order and cannot change the predicted component.

Every checkpoint records scope (`shared_six_environment` for magnitudes or the named environment for availability), component, seed, feature schema hash, source/split hashes, best iteration, XGBoost version, training configuration, and validation gate. Production ensembles and candidate-by-RP prediction tables are frozen before optimization.

The experiment inputs include a fixed companion study reference table and the upstream validation-summary identity. Development-side reproduction reports matching validation metrics and raw differences without an invented tolerance. Official-test reproduction is deferred until the complete pre-final freeze because those samples are protected in E003; the later comparison is diagnostic and cannot change the surrogate or optimizer campaign.

## Final production-component diagnostic

After the complete pre-final freeze and only after official-test access is authorized, evaluate the exact frozen production components at the original measured AP coordinates on official-test RPs. Record only RSS conditional-magnitude RMSE, RTT conditional-magnitude RMSE, and four-state joint-availability multiclass log loss under the frozen target definitions.

These are held-out-RP predictive diagnostics. They cannot be used for fitting, early stopping, RL training, layout or seed selection, stopping, reruns, rescue, exclusion, adaptation, or model replacement. They do not validate virtual relocated coordinates and do not change the primary positioning endpoint.

## Limitations

Held-out-original-AP evidence in CP8A/CP10/CP11 is prior support for relocation-compatible features, not measured validation at virtual coordinates. The production availability map is the most-probable learned joint state, not physical link truth or repeated-scan variability. Simultaneous multi-AP use assumes the per-link surrogate can be composed across AP coordinates; correlated environmental changes and AP–AP interactions are not modelled. These limits bind every E003 claim.
