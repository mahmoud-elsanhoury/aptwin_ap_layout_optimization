# Joint multi-AP AP-Twin/RL scientific plan

This document records the initial experimental specification. The executed fixed-request budget and final evaluation scope are described in the joint optimization implementation guide.


## Fixed scientific question

Given a known indoor floorplan and a trained measurement-based AP-Twin, to what extent can reinforcement learning jointly optimize multiple Wi-Fi AP locations to improve indoor positioning accuracy using RSS, RTT, and hybrid RSS/RTT positioning?

The study asks whether joint layouts found by RL improve downstream positioning within the six studied measured environments and the frozen AP-Twin surrogate. It does not test physical relocation or unseen-building generalization.

## Minimal experimental program

The experimental methodology contains five ordered phases:

1. freeze inputs, development/final accessors, candidate domains, and reused positioning settings;
2. assess compatibility with the companion model and reconstruct only the established shared XGBoost wall-context RSS/RTT family because direct checkpoint reuse is unavailable/incompatible, and fit the CP11-derived identity-neutral link-availability components using development evidence only;
3. exhaustively score the original-layout one-swap neighbourhood as a shared implementation sanity check and single-AP reference;
4. run joint-layout Maskable PPO and the compact comparator set on development evidence, then freeze every selected layout and execution rule;
5. open the final RP partition once, evaluate only the frozen layouts and controls, and compute the prespecified production-component diagnostics at original measured AP coordinates.

No final-evaluation value may affect model fitting, availability semantics, positioning settings, RL/baseline configuration, seeds, stopping, or layout selection.

## Resolved audit prerequisites

### Production AP-Twin identity

The upstream audit found no serialized shared checkpoint for the original companion study `XGB_WALL_CONTEXT` winner. The preserved CP6/CP8A/CP10/CP11 checkpoints are AP-held-out models and are not used as interchangeable relocated AP slots. In the original source, `LOS_flag` is a raw per-row LOS annotation keyed by the original AP identity, while `LOS_known` records only source-column presence. Wall crossings, obstruction, and endpoint context are geometrically derivable but already occur as distinct model inputs; no equivalence to the raw LOS fields is established. The relocation implementation explicitly removes both raw LOS inputs and produces a 19-feature coordinate/floorplan interface. Direct reuse is therefore not compatible with virtual AP coordinates.

E003 reconstructs only that established XGBoost wall-context winning family through the specified 19-feature relocation-compatible CP8A/CP11 interface. Five RSS and five RTT magnitude members, using seeds 11, 22, 33, 44, and 55, are shared across all six environments, as in the original link-centric AP-Twin. AP identity is neither a feature nor an assignment rule. No RF, MLP, GNN, CNN, MDN, or other model-selection branch is run.

For each seed, shared magnitude gradient fitting pools frozen subtrain identities across the six environments and early stopping uses the pooled frozen validation identities. Availability remains fitted within each environment. The fitted models are not refitted on validation targets. “Full” means that no original AP identity is held out from the production fit, not that validation targets enter gradient fitting.

The production magnitude prediction is the arithmetic mean of the five shared seed-model predictions. This removes arbitrary seed selection without changing the XGBoost component family. Seed-member results remain a sensitivity diagnostic, not five independent experiments. Companion-model test values are fixed references; current official-test reproduction is delayed until authorized post-freeze access and cannot affect the campaign.

### Link availability at relocated coordinates

Original observed-link masks are forbidden at candidate coordinates. One identity-neutral four-state joint availability ensemble per environment is fitted with the CP11 target definition and the same 19 features. Its states are neither, RSS only, RTT only, and both. This joint model is preferred over separate CP10 binary decisions because it preserves within-link RSS/RTT state dependence without two arbitrary thresholds. At a new AP–RP coordinate, class probabilities are averaged over the five seed models and the unique maximum-probability state determines availability. No probability threshold is introduced. An exact maximum tie between states with different modality availability makes that AP–RP prediction unresolved; it is recorded and not broken to favour a method.

The rule is deterministic and common to RL and every comparator. It avoids CP11's Monte Carlo propagation and cross-link sampling assumption while preserving RSS/RTT dependence at each AP–RP identity. It does not establish physical visibility at virtual coordinates.

If RSS is unavailable, that AP is absent from the fingerprint; no RSS value is imputed. If RTT is unavailable, that anchor is absent from multilateration. Hybrid positioning uses the existing position-level fusion when both estimates succeed, falls back to the single successful modality, and fails when both fail.

### Evidence roles

- Frozen subtrain RPs: component gradient fitting and RSS reference fingerprints during development.
- Frozen validation RPs: component early stopping, validation gates, layout scoring, RL learning, comparator development, and layout selection. They are development evidence only.
- Official test RPs: one-time final evaluation after the complete pre-final freeze, including the three prespecified production-component diagnostics at original measured AP coordinates. They are held out prospectively from this branch, but they were examined in the companion study and therefore are not described as newly unseen independent evidence.

The final RSS reference map uses the complete frozen subtrain-plus-validation development RP set; final queries are official-test RPs. This change in reference-map size is fixed prospectively and applies to every final layout.

The upstream CP1 positioning configuration is inherited as a fixed prior method setting rather than retuned: unweighted RSS kNN with `k=21`, linear-loss RTT multilateration with its existing rank/numerical checks, and position-level hybrid fusion with `alpha_RSS=0.033663064739976226` and `alpha_RTT=0.9663369352600237`. This resolves positioning-parameter selection without using active-study outcomes.

## Environments and layout domain

The environments are Apartment, Building, Corridor, Lecture Theatre, Office, and Office2. The AP count equals the usable original count in each environment. The coordinate domain is the deduplicated union of the audited RP-supported development candidates and the original usable AP coordinates. Including the origins permits unchanged and partially relocated layouts; it introduces no inferred coordinate.

| Environment | AP count | RP-supported candidates | Total coordinates after audited no-overlap union | Complete unordered layouts | Original one-swap neighbours |
|---|---:|---:|---:|---:|---:|
| Apartment | 4 | 81 | 85 | 2,024,785 | 324 |
| Building | 13 | 483 | 496 | 15,069,682,904,344,860,163,735,440 | 6,279 |
| Corridor | 4 | 85 | 89 | 2,441,626 | 340 |
| Lecture Theatre | 5 | 88 | 93 | 51,971,283 | 440 |
| Office | 3 | 28 | 31 | 4,495 | 84 |
| Office2 | 5 | 81 | 86 | 34,826,302 | 405 |

Layouts are unordered fixed-cardinality subsets. Coordinates are ordered lexicographically only for canonical serialization and action addressing. No duplicate coordinate is allowed. Candidate coordinates are virtual supports, not mounting-feasibility claims.

## Positioning objectives

RSS, RTT, and hybrid are optimized in separate strata. For modality `m`, `J_m(L)` is positioning RMSE in metres on the complete development query set when every query has a valid estimate. A proposal with any complete positioning failure has undefined `J_m`; it is not accepted as a new state and receives zero reward because the state does not change. The failed proposal is retained and counts against the method's oracle-call record. This avoids a favourable or arbitrary failure penalty.

For an accepted transition from layout `L_t` to `L_{t+1}`:

`r_t = J_m(L_t) - J_m(L_{t+1})`.

The undiscounted episode return therefore equals the reduction in development RMSE from the original layout to the terminal valid layout. The original twin-origin layout must have complete development success for the stratum; otherwise that environment–modality stratum is unavailable.

## RL formulation

- Separate agent for each environment and modality; no transfer or unseen-environment policy claim.
- State: binary occupancy vector over the canonical coordinate domain plus the fraction of the episode move allowance remaining.
- Action: one categorical action encoding `(canonical occupied-coordinate rank, destination coordinate)`, plus `STOP`.
- Structural mask: source rank must exist; destination must be unoccupied and different from the source. Score-invalid layouts are not added to the action mask because doing so would make the mask depend on unobserved episode history; if proposed again, they fail identically and are recorded again.
- Accepted moves canonicalize the resulting unordered layout. APs may be moved more than once.
- Episode starts at the original layout and stops on `STOP` or after `M` action attempts, where `M` is the environment's AP count. Any admissible layout is reachable from the original in at most `M` accepted swaps.
- Primary algorithm: Maskable PPO. A flattened categorical mask exactly expresses the joint source/destination constraint without AP-label dependence. Invalid-action masking has a policy-gradient justification, and the maintained implementation supports masked discrete actions.
- Five fixed RL seeds: 11, 22, 33, 44, and 55. The seed set is inherited prospectively and is descriptive, not inferential.

The contract freezes the PPO configuration. `gamma=1` preserves the undiscounted telescoping objective; other non-scientific optimizer parameters use one fixed, explicitly serialized configuration and are not tuned.

## Compact comparator set

1. measured original layout: descriptive positioning anchor only;
2. AP-Twin origin layout: primary within-surrogate control;
3. exhaustive original-layout one-swap search: sanity check and prior single-AP-scale reference;
4. uniform random layout search without replacement;
5. deterministic steepest-improvement one-swap local search;
6. complete exhaustive joint-layout search only when the full domain is certified tractable within the fixed six-hour individual-job cap.

The local search is the single conventional optimizer because it matches the fixed-cardinality swap neighbourhood exactly and requires no population, mutation, covariance, or penalty tuning. GA, PSO, CMA-ES, and differential evolution are not added: each would introduce repair and tuning choices without removing a methodological need left by the local and random references.

All optimizers receive the same development scorer. Primary nonexact algorithm comparisons use best-so-far curves at a common number of objective requests derived after execution as the minimum completed request count across the five complete PPO and five complete random-search runs in that stratum. Local or exact methods that terminate by certified exhaustion/local optimality carry their terminal best value forward; a method stopped by failure or time without such completion cannot be carried beyond its recorded requests. This count rule is outcome-independent.

Exact search is a reference, not forced. A development-only timing/resource preflight may certify full enumeration only from the frozen domain size, the actual frozen scorer, the actual Roihu allocation/resources intended for execution, and the six-hour job cap; objective values cannot affect the classification. Global regret is reported only if enumeration completes. Its nonnegative gap is measured relative to the certified optimum; zero/equality is best, and RL is not required to outperform the optimum. Otherwise only regret to the best member of the frozen comparison set is reported.

Roihu is the execution platform. Interactive allocations/Jupyter are limited to smoke tests, implementation checks, profiling, and development debugging. Production component fitting, PPO, random search, deterministic local search, tractable exhaustive search, and final frozen evaluation use scripted reproducible jobs.

## Sanity phase

Before any joint optimizer, every available environment–modality stratum exhaustively evaluates the original layout and all one-swap neighbours. The same work supplies the single-AP reference. Tests must confirm canonical action semantics, direct-score equality, cache equality, reward telescoping, structural masks, and exact recovery of the best one-swap layout. A one-rollout Maskable PPO smoke run checks the interface only; its performance is not a gate. Any semantic mismatch blocks that stratum as an implementation defect; failure to find the exact optimum in the smoke run does not.

## Final comparison and inference

Every seed-specific layout and the prospectively selected development-best representative are frozen before official-test access. Final evaluation compares each optimized layout with AP-Twin origin on identical final RPs. Because failures can change the success population:

- each layout's RMSE, median, P95, and success/failure rate are reported on its own successful RPs;
- RMSE differences are also reported on the pairwise common-success RP set;
- an unqualified improvement requires no more complete failures than AP-Twin origin and strictly lower common-success RMSE;
- worse, tied, mixed, unavailable, and failure-dominated results are retained.

At the original measured AP coordinates only, the frozen production components also report official-test RSS and RTT conditional-magnitude RMSE and four-state joint-availability multiclass log loss. These are held-out-RP surrogate diagnostics only. They cannot affect any fit, run, layout, seed, stopping, exclusion, rescue, or replacement decision, do not validate virtual relocated coordinates, and do not change the positioning endpoint.

The environment is the scientific unit. RPs are nested finite evaluation locations, and seeds are repeated optimizer/model runs, not independent environments. Results are reported per environment and as an equal-environment descriptive macro-summary where defined. No population confidence interval or unseen-building inference is made from six environments.

## Falsification and claim ceiling

The intended RL-improvement claim is not supported for a modality or environment when RL fails to improve over AP-Twin origin under the rule above or is failure-dominated. Competitiveness is a separate comparison against random search and deterministic local search at the frozen common request budget. When exhaustive joint search completes, RL is assessed by its nonnegative optimality gap; equality/zero gap is the best possible result and outperforming the certified optimum is neither required nor possible. If results are mixed, the conclusion is environment/modality dependent. RL need not win.

The maximum claim is: within the six studied measured floorplans, prospectively held-out final RPs, and the frozen AP-Twin/link-availability surrogate assumptions, the specified RL procedure can or cannot improve joint multi-AP layouts for downstream RSS, RTT, and hybrid positioning relative to the specified controls.

No claim is permitted about physical relocation, mounting feasibility, exact physical link visibility, unseen floorplans, universal optimality or RL superiority, coverage/capacity, antenna orientation, transmit power, or an independent fresh replication.

## Targeted method source

- Huang and Ontañón, “A Closer Look at Invalid Action Masking in Policy Gradient Algorithms,” FLAIRS 2022, DOI 10.32473/flairs.v35i.130584.
- Stable-Baselines3 Contrib Maskable PPO documentation, used only to verify support for masked categorical action spaces: https://sb3-contrib.readthedocs.io/en/v2.3.0/guide/algos.html
