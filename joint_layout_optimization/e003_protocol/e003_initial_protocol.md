# Experiment E003 — AP-Twin-guided joint multi-AP layout optimization

This document describes the initial joint-optimization protocol. The executed search used the subsequent fixed-request configuration ([fixed scorer-request configuration](../e003_outputs/layout_search_records/cpu_fixed_work_v1/fixed_scorer_request_budget.json)), including CPU PPO and a 100,000-layout enumeration limit. The initial GPU and time-cap provisions below describe the proposed protocol, not the executed budget. The separate approval record required by the initial protocol was not located in the materials reviewed.

## Scientific question

Given a known indoor floorplan and a trained measurement-based AP-Twin, to what extent can reinforcement learning jointly optimize multiple Wi-Fi AP locations to improve indoor positioning accuracy using RSS, RTT, and hybrid RSS/RTT positioning?

## Hypotheses and falsification

For each environment and modality, the primary question is whether the frozen Maskable PPO procedure selects a joint layout that improves final positioning relative to the AP-Twin origin layout without increasing complete positioning failures.

RL improvement is assessed only against AP-Twin origin. The RL-improvement hypothesis is not supported in a stratum if its representative layout has more final failures than AP-Twin origin, does not have lower RMSE on their common-success final RPs, or is unavailable.

RL competitiveness is assessed separately against uniform random search and deterministic local search at the frozen common request budget. Where complete exhaustive joint search finishes, report the nonnegative development optimality gap `J_m(L_RL) - J_m(L_exact)`. Zero gap, including exact equality, is the best achievable result; RL is not required to outperform the certified exact optimum. Worse, tied, mixed, failed, suboptimal, and environment-dependent results remain valid evidence.

## Experimental unit

The environment is the scientific unit: Apartment, Building, Corridor, Lecture Theatre, Office, and Office2. The modality-specific layout decision is made separately for RSS, RTT, and hybrid positioning, yielding at most 18 available strata.

RPs, AP–RP links, repeated scans, layout evaluations, action steps, and seeds are nested/repeated observations, not independent environments. The six environments form a fixed studied set; no larger-building population inference is authorized.

## Data and roles

Training/subtrain:

- Frozen upstream subtrain RPs and all coordinate-defined original AP identities. RSS/RTT magnitude reconstruction pools the six environments exactly as the original shared AP-Twin family did; joint availability remains fitted separately within each environment.
- Permitted for XGBoost gradient fitting, target aggregation, training-side constant/prevalence baselines, and RSS development reference fingerprints.

Validation/development:

- Frozen upstream validation RPs.
- Permitted for XGBoost early stopping and component gates, AP-Twin layout scoring, one-swap sanity, RL/baseline development, and layout selection.
- Development evidence only; it supports no confirmatory claim.

Protected/final:

- Authors' official test RPs for each environment.
- Inaccessible until the complete E003 pre-final freeze.
- Permitted after that freeze for final positioning evaluation and for the prespecified production-component diagnostic at original measured AP coordinates only.
- Held out prospectively from E003 optimization, but historically exposed upstream; not a newly unseen independent test.

All repeated scans of an RP remain in one role. Exact membership and source hashes must be frozen before any fitting. The role policy in `data_split_policy.md` is binding.

## Prospective inputs and forbidden information

Permitted before final access:

- subtrain and validation measurements, coordinates, repeated-scan availability counts, and RP identities;
- verified original AP coordinates and coordinate scales;
- the frozen development candidate inventory;
- the verified vector floorplans and exact relocation-compatible feature generator;
- prior CP1/CP8A/CP10/CP11 code/configuration/checkpoints and reports as prior infrastructure/evidence only.

Forbidden before the pre-final freeze:

- official-test coordinates or RSS/RTT values;
- saved official-test predictions or results;
- any final-evaluation-derived method, model, parameter, seed, stopping, layout, exclusion, or rescue decision.

Historically known upstream test results cannot be used operationally. Development and final accessors must be separate and path/schema guarded.

During a source inspection on 2026-09-07, a read-only search displayed several raw official-test header/sample lines. This was sample-level exposure, not metadata-only access. The record reports that these values were not processed, fitted, or used to select or change methods. See `provenance/test_data_access_deviation.md` for the deviation and the unresolved approval record.

## Environment, AP count, and coordinate domains

The fixed AP count is the number of usable original APs. The admissible coordinate set is the deduplicated union of the audited RP-supported subtrain/validation candidates and verified original usable AP coordinates.

| Environment | Fixed AP count `M` | Audited total coordinates `C` | Audited `C choose M` |
|---|---:|---:|---:|
| Apartment | 4 | 85 | 2,024,785 |
| Building | 13 | 496 | 15,069,682,904,344,860,163,735,440 |
| Corridor | 4 | 89 | 2,441,626 |
| Lecture Theatre | 5 | 93 | 51,971,283 |
| Office | 3 | 31 | 4,495 |
| Office2 | 5 | 86 | 34,826,302 |

Reconstruct and hash these sets from the authoritative sources. Any count or coordinate mismatch stops before fitting. A layout is an unordered subset of exactly `M` distinct coordinates. Canonical lexicographic coordinate order is used only for serialization and action addressing. No coordinate outside the frozen set and no duplicate position is allowed.

## Production AP-Twin model

### Reuse audit and authorized fallback

The original AP-Twin established `XGB_WALL_CONTEXT` as the shared six-environment winning RSS/RTT model family. The upstream repository preserves its training/evaluation code, feature construction, split definition, fixed seeds, validation/test predictions, metric tables, and companion study, but it does not preserve a serialized final shared XGBoost checkpoint: the only non-AP-specific serialized objects are preprocessing scalers, while the available CP6/CP8A/CP10/CP11 boosters are AP-held-out models. Those AP-specific boosters cannot be assigned to arbitrary relocated AP slots.

Direct reuse is also semantically incomplete. In the original source, `LOS_flag` is constructed by testing an original `AP_id_raw` against the raw measurement row's `LOS APs` annotation, so it is measured/annotated and AP-identity-dependent. `LOS_known` records only whether that raw source column exists. The floorplan code can derive wall crossings, `obstructed_path`, and endpoint wall context, but those quantities are already separate inputs in the 21-feature winner and are not established replacements for either raw LOS field. The verified CP8A relocation code therefore removes `LOS_flag` and `LOS_known` and deterministically generates the remaining 19 inputs; it does not reconstruct LOS. E003 consequently uses the relocation-compatible reconstruction: reconstruct only the established shared XGBoost wall-context RSS/RTT family, using its original data roles, five seeds, XGBoost settings, early-stopping rule, and seed aggregation, with the specified CP8A/CP11 relocation-compatible wall-context interface. This is a prospective relocation-compatible reconstruction of the winning family, not a claim of byte-identical recovery of the original model checkpoint. No RF, MLP, GNN, CNN, MDN, or model-selection branch is run.

### Feature and target definitions

Use the exact CP8A/CP11 19-feature order:

`RX_x, RX_y, AP_x, AP_y, dx, dy, distance, wall_cross_count_total, wall_cross_count_internal, wall_cross_count_external, obstructed_path, AP_dist_nearest_wall, AP_dist_nearest_external_wall, AP_dist_nearest_internal_wall, RP_dist_nearest_wall, RP_dist_nearest_external_wall, RP_dist_nearest_internal_wall, AP_near_wall_1m, RP_near_wall_1m`.

Aggregate targets at AP–RP identity level within each environment before pooling the magnitude-model rows:

- RSS magnitude: arithmetic mean over repetitions with finite RSS strictly greater than -200 dBm;
- RTT magnitude: arithmetic mean in metres over repetitions with raw RTT finite, strictly positive, and below the 100000 mm missing sentinel;
- joint availability: CP11 grouped counts for `neither`, `RSS_only`, `RTT_only`, and `both`. A state has structural zero probability only when absent from the complete authorized development data; a state present outside the fitting population cannot be smoothed or invented and causes gate failure if the fitted component cannot represent it.

No original AP identity, observed availability mask, measured signal, measured LOS field, or final information is a feature.

### Fit

For every seed in `[11, 22, 33, 44, 55]`, fit two shared six-environment magnitude members:

- one RSS conditional-magnitude XGBRegressor;
- one RTT conditional-magnitude XGBRegressor.

Each shared magnitude fit pools every usable original AP identity across all six environments, uses pooled subtrain identities for gradient fitting and pooled validation identities for early stopping, and saves the booster through its best validation iteration without refitting on validation. The production result is the arithmetic mean of all five fixed-seed members; no seed is selected or cherry-picked.

Separately, for every environment and the same five seeds, fit one four-state joint-availability XGBClassifier using all usable original AP identities in that environment. This is the identity-neutral CP11 construction required to predict availability at virtual coordinates; no preserved AP-held-out checkpoint is relabelled as a production component.

Use the inherited settings throughout: 700-estimator ceiling, depth 6, learning rate 0.03, subsample 0.9, column subsample 0.9, all available CPU threads, and 30-round validation early stopping. Magnitudes use `reg:squarederror`/RMSE without sample weights. Availability uses CP11's grouped multinomial construction, `multi:softprob`/multiclass log loss, and grouped count weights. The execution environment must support validation early stopping and best-iteration prediction; silently replacing it with a fixed final boosting round is forbidden. No preprocessing is applied to XGBoost inputs. No new architecture or hyperparameter search is permitted.

### Component gate

Before layout construction, verify feature reproduction, role isolation, finite checkpoints, normalized probabilities, best-iteration persistence, and exact provenance. For each environment, evaluate the shared magnitude ensemble members on that environment's validation identities and the local availability ensemble on that environment's validation identities. The five-seed mean validation loss must be strictly lower than the corresponding environment's subtrain-derived baseline: conditional-target mean for magnitude RMSE and joint-state prevalence for multiclass log loss. A nonfinite member or failed gate makes the affected environment–modality stratum unavailable; no regularization, clipping, alternate component, or retuning is allowed. Hybrid requires both magnitudes and joint availability.

### Companion AP-Twin comparison

The experiment inputs specify the companion study XGB-WallContext table values and the upstream validation-summary identity as reference values. Before RL, it must report, without an invented pass tolerance, the reconstructed model's permitted development/validation RSS and RTT metrics beside the corresponding companion validation metrics, including environment values and scenario-macro summaries, with raw differences. A schema, role, metric-definition, seed-aggregation, best-iteration, or provenance mismatch blocks progression; numerical differences are retained and cannot trigger tuning.

The companion study's published headline geometry- and row-level scenario-macro values were computed on the official test RPs. They are displayed as fixed reference values before final access, but current-model values on that same population are not computed until the complete pre-final freeze and separately authorized protected access. The later comparison is diagnostic only and cannot alter reconstruction, RL, layouts, seeds, stopping, exclusions, or rescue decisions.

### Production ensemble and availability rule

Magnitude equals the arithmetic mean of the five member predictions. Every member and mean must be finite; RSS must be strictly greater than -200 dBm and RTT strictly between zero and 100 m. A violation omits that modality link and is recorded.

Availability equals the unique maximum state of the arithmetic-mean five-member joint probability vector. No probability threshold or Monte Carlo link sampling is used. If the maximum is exactly tied between states with different availability semantics, the AP–RP availability is unresolved and any resulting score failure is retained. A tie between states with identical modality semantics may use those shared semantics while retaining the tie record.

RSS-unavailable links are absent from fingerprints; no imputation is permitted. RTT-unavailable links are absent from multilateration. The same frozen candidate-by-RP predictions are used by every optimizer and control.

## Positioning methods

The upstream frozen CP1 settings are inherited without active-study selection:

- RSS: common-AP unweighted kNN fingerprinting, `k=21`, no missing-RSS imputation;
- RTT: linear-loss SciPy nonlinear least squares in metres, valid positive ranges only, AP geometry must affinely span 2-D, and solver success/finite cost/full-rank final Jacobian are required;
- hybrid: position-level fusion with `alpha_RSS=0.033663064739976226`, `alpha_RTT=0.9663369352600237`, RSS-only or RTT-only fallback, and failure if neither modality succeeds.

Development RSS reference RPs are subtrain and queries are validation. Final RSS reference RPs are the complete subtrain-plus-validation development set and queries are official test. RTT and hybrid use the same development/final query roles.

## Layout score and failures

For modality `m`, `J_m(L)` is RMSE in metres over the complete validation query set only when all validation queries produce valid positions. The AP-Twin origin layout must have defined `J_m`; otherwise the stratum is unavailable.

An evaluated proposal with any failed validation query or nonfinite score is score-invalid. It is logged, does not replace the current valid layout, receives reward zero because the layout is unchanged, consumes one action attempt, and counts as an oracle request. It is not added to later action masks; the mask remains a deterministic function of the stated layout. No numeric failure penalty is introduced.

Failure reasons are retained verbatim:

- RSS: no common reference AP or nonfinite estimate;
- RTT: no physical range, nonidentifiable AP geometry, solver exception/nonconvergence, nonfinite solution/cost, or rank-deficient final Jacobian;
- hybrid: both modalities failed; single-modality fallback remains valid;
- model: unresolved availability, nonfinite prediction, RSS at/below sentinel, or RTT nonpositive/at-or-above sentinel;
- action: absent source rank, occupied destination, source-equals-destination, duplicate coordinate, or coordinate outside domain.

Structural invalid actions are masked before sampling and never scored. No failure may be repaired, imputed, clipped, excluded, or converted to a favourable endpoint.

## RL formulation and frozen configuration

Train a separate agent for each available environment–modality stratum.

State:

- binary occupancy vector of length `C` in frozen coordinate order;
- one scalar equal to remaining action attempts divided by `M`.

Action:

- flattened categorical `(source_rank, destination_index)` for `M*C` possible moves;
- one additional `STOP` action;
- after an accepted move, sort the coordinate subset canonically.

The episode begins at the AP-Twin origin layout and ends on `STOP` or after `M` action attempts. APs may be moved more than once. For an accepted transition:

`r_t = J_m(L_t) - J_m(L_{t+1})`.

Rejected score-invalid proposals self-loop with reward zero. No reward normalization or shaping is permitted.

Primary algorithm: version-pinned `stable-baselines3-contrib` Maskable PPO with one CPU environment and the following explicit configuration:

| Parameter | Value |
|---|---:|
| policy | MLP, separate 64–64 tanh actor and critic |
| learning rate | 0.0003 constant |
| rollout steps | 2048 |
| batch size | 64 |
| epochs per update | 10 |
| discount `gamma` | 1.0 |
| GAE lambda | 0.95 |
| clip range | 0.2 constant |
| entropy coefficient | 0 |
| value coefficient | 0.5 |
| maximum gradient norm | 0.5 |
| advantage normalization | enabled |
| target KL | none |
| observation/reward normalization | none |
| device | CUDA/GPU on Roihu |

All remaining constructor defaults, library versions, source hashes, floating types, and optimizer settings must be serialized before the first smoke run. A library default that conflicts with the table is overridden by the table. No PPO parameter tuning is permitted. RL seeds are `[11, 22, 33, 44, 55]`.

For each seed, retain the best valid layout encountered by development `J_m`; exact objective ties retain the full tie set and choose the lexicographically first serialization only as the executable representative. Across seeds, freeze every seed layout and select the development-best representative by the same rule before final access.

Each seed job runs until the existing six-hour active-compute cap or complete domain exhaustion. Platform interruption may resume only from a hash-verified checkpoint; cumulative active compute remains capped. The last fully committed PPO update and all previously evaluated layouts remain authoritative at the cap.

## Controls and baselines

### B000 measured origin

Positioning at the measured original topology is reported after final access as a descriptive anchor. It is not treated as measured evidence for a virtual layout.

### B001 AP-Twin origin

Score the original AP coordinates through the same production ensemble, availability rule, and positioner. This is the primary within-surrogate control and initial RL state.

### B002 exhaustive one-swap reference and sanity

Before joint optimization, exhaustively evaluate the original layout and all `M(C-M)` layouts obtained by one source/destination swap. This must complete within one six-hour job for the stratum or the stratum is unavailable. It supplies the single-AP relocation reference.

Before expensive optimization, verify the complete-layout adapter at every original layout and at the five previously frozen CP11 relocation coordinates (Apartment AP5, Building AP6, Corridor AP4, Lecture Theatre AP1, and Office2 AP5). This is a narrow implementation check: reproduce the relocation-compatible features, compare cached and direct common-evaluator scores, preserve the recorded coordinate transition, and expose any failure. It does not rerun the AP-sensitivity experiments or use its outcome to select a method.

Also verify canonical transition equality with direct layout construction; cached versus uncached score identity; reward telescoping; masks; retained failures; and exact recovery of the best valid one-swap layout by enumeration. Run one complete Maskable PPO rollout as an interface smoke test; its optimization performance is not a pass criterion.

### B003 random search

For each fixed seed, sample complete layouts uniformly without replacement from the canonical fixed-cardinality domain, including the origin as the initial evaluated layout. Stop on domain exhaustion or the six-hour cap. Invalid layout scores remain counted and recorded; do not resample to hide them.

### B004 conventional optimizer

Use deterministic steepest-improvement one-swap local search from the origin. At each iteration, evaluate the complete lexicographically ordered one-swap neighbourhood, preserve all exact minimizers, and move to the lexicographically first strict minimizer only as the executable representative. Stop after a complete scan finds no strict improvement, domain exhaustion, or the six-hour cap. A partial final scan is retained as time-truncated and does not certify local optimality.

### B005 exact joint reference

Attempt complete enumeration only when an outcome-independent preflight using the frozen domain size, the actual frozen scorer, the actual Roihu allocation/resources intended for execution, measured development-only timing, and six-hour cap classifies completion as feasible. Objective values cannot affect the classification. Only completed enumeration certifies the optimum and permits global regret. The exact-reference gap is `J_m(L_selected) - J_m(L_exact)`: zero is best and a negative value is an integrity defect, not evidence that an optimizer outperformed the optimum. No unapproved branch-and-bound or heuristic lower bound is substituted.

The prior one-AP relocation outcomes are background only; B002 is recomputed under E003's frozen production model, availability, domain, and development population.

## Fair comparison budget

Every layout-score request—including cache hits, repeats, and failed proposals—is logged in order. For a stratum with complete five-seed PPO and random runs, define the common comparison request count as the minimum completed request count across those ten runs. Compare best-so-far development scores at that prefix. This count depends only on run completeness and request logs, not score values.

A local/exact method that terminates by certified local optimality or domain exhaustion carries its terminal best forward. A method that stops through resource or execution failure before the common count is not extrapolated; that matched comparison is unavailable. Wall-clock time is reported only as operational context and supports no efficiency-superiority claim.

## Metrics

Primary endpoint: positioning RMSE in metres, with median, empirical P95, and success/failure summaries computed by the frozen upstream `positioning/metrics.py` definitions.

Primary comparison for each frozen layout versus AP-Twin origin:

- RMSE difference on the pairwise common-success final RPs;
- complete failure-count difference;
- `improves` only when the candidate has no more failures and strictly lower common-success RMSE.

Supporting endpoints: median error, empirical P95 error, positioning success/failure rate, development-to-final change, number of coordinates relocated from origin, and per-seed results.

Optimizer diagnostics: best-so-far development `J_m`, oracle requests, exact global regret only when B005 completes, otherwise comparison-set regret explicitly named as such. Exact-reference regret is nonnegative by definition; zero/equality is the best achievable outcome.

Component diagnostics: validation loss versus gate baseline, exact availability ties, probability entropy/member disagreement at origin and selected layouts, and five matched member-specific endpoint values.

Final production-component diagnostics, computed once after the complete pre-final freeze at the original measured AP coordinates on official-test RPs:

- RSS conditional-magnitude RMSE;
- RTT conditional-magnitude RMSE;
- four-state joint-availability multiclass log loss.

These three quantities diagnose held-out-RP prediction by the exact frozen production surrogate used in E003. They are not fitting, early-stopping, RL-training, layout-selection, seed-selection, stopping, rescue, exclusion, or replacement criteria; they cannot trigger a rerun or adaptation. They do not validate virtual relocated AP coordinates and do not change the primary positioning endpoint.

No significance test, confidence level, practical-effect threshold, composite score, favourable subgroup, or post-hoc metric is authorized.

## Comparison population and aggregation

Retain every frozen development and final RP. Each layout's RMSE/median/P95 is reported on its own successful population with numerator/denominator. Pairwise RMSE comparison uses the explicit common-success intersection and reports its size. If empty, the RMSE comparison is unavailable.

Report every environment and modality separately. An equal-environment descriptive macro-mean may be reported only over a clearly named common set of available environments; never silently drop an unavailable stratum. Environment counts, not RP/link/layout counts, delimit cross-environment evidence.

## Uncertainty and repetitions

- XGBoost members: five fixed seeds, ensembled for primary production and reported individually only as matched sensitivity.
- PPO/random: five fixed seeds, all retained; median/range descriptive only.
- RPs: complete finite sets; no iid bootstrap or population interval.
- availability/virtual relocation: structural limitations and diagnostics, not a synthetic confidence interval.

No outcome-triggered extra seed, retraining, rerun, or repetition is permitted.

## Exactness, stopping, and resource rules

All reusable candidate-by-RP predictions and layout scores must be deterministic and cache-keyed by input/model/config hashes. Repeated scoring of an identical layout must be bitwise identical under the frozen environment; otherwise stop as an implementation defect rather than introduce a numerical tolerance.

Exact equality preserves a tie. No numerical-equivalence or practical-effect tolerance is added. Report raw differences at sufficient precision.

The initial plan used one 36-hour allocation on Roihu with four GH200 GPUs and an aarch64/CUDA environment. CPU methods would share that allocation. The 90 predefined PPO runs would be assigned to four workers in a fixed order, with at most one run per GPU and no dependence on completion order. Interactive sessions were for checks and profiling; production runs would use the scripted workflow.

If the allocation ended before the planned runs were complete, execution would stop at verified checkpoints. A continuation would preserve the configuration, completed and unfinished runs, and cumulative compute accounting. The allocation wall time was not a scientific stopping criterion.

The exact-search tractability preflight must use the actual frozen scorer and the actual Roihu allocation/resources intended for execution. The six-hour per-job cap is operational only. Component fitting stops by the inherited 30-round early-stopping rule; PPO/random stop by domain exhaustion or cap; local search by certified local optimum/domain exhaustion/cap; exact search by complete domain exhaustion or is not an exact result.

## Protected-evaluation freeze point

Before the first official-test path is resolved, freeze and hash all items listed in `data_split_policy.md`, including every model, prediction cache, algorithm configuration, random seed, run log, development result, exact classification, and selected layout. The freeze must state that no alternate/rescue layout exists.

After first final access:

- evaluate only frozen origin, baseline, seed-specific, and representative layouts;
- compute only the three frozen production-component diagnostics at original measured AP coordinates;
- perform no fitting, selection, stopping, retuning, new seed, new metric, exclusion, or rescue;
- preserve all failures, unavailable strata, and negative results;
- use the final accessor and first-access ledger.

## Conditions making a stratum or experiment unavailable

- source/split/coordinate/domain/hash mismatch;
- feature reproduction failure;
- production component gate failure or nonfinite member;
- unresolved availability prevents a defined origin/development score;
- AP-Twin origin lacks complete development positioning success;
- exhaustive one-swap sanity cannot complete within the frozen resources;
- action/reward/cache/mask equivalence test fails;
- required Maskable PPO implementation cannot reproduce the frozen configuration;
- premature final access or any protected-outcome influence;
- no valid final common-success population for a requested comparison.

Unavailable strata remain unavailable. No component, model, coordinate, penalty, optimizer, or population may be substituted without a separately specified and justified experimental protocol.

E003 as a whole is scientifically insufficient for the fixed question if no environment is available for any one of RSS, RTT, and hybrid, or if RL cannot be executed against both random and conventional baselines. Report the resulting limitation rather than silently narrowing the evaluation scope.

## Required outputs

- source/split/candidate/model/config manifests and access ledger;
- component validation/gate tables and frozen checkpoints;
- candidate-by-RP prediction/availability cache with provenance;
- one-swap sanity results and implementation checks;
- per-request optimizer traces and resource logs;
- every seed-specific and representative frozen layout;
- final per-RP estimates/errors/failures and per-environment summaries;
- final RSS/RTT conditional-magnitude RMSE and four-state joint-availability multiclass log loss at original measured AP coordinates, labelled diagnostic;
- exact/global or comparison-set regret with correct naming;
- negative/tied/mixed/unavailable register;
- claim/evidence/limitation matrix preserving the surrogate and test-data interpretation boundaries.


## Protocol status

The initial protocol required explicit approval before execution. The corresponding separate approval record was not found in the reviewed materials. The executed fixed-request settings and completed evaluation scope are described in the [joint optimization guide](../README.md) and [reproduction report](../../provenance/E003_REPRODUCTION_REPORT.md).
