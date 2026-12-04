# E003 data and evidence-role policy

This document records the initial experimental specification. The executed fixed-request budget and final evaluation scope are described in the joint optimization implementation guide.

## Fixed role assignment

| Role | RP population | Permitted uses | Forbidden uses |
|---|---|---|---|
| Component fitting | frozen upstream subtrain RPs | XGBoost gradient fitting; target aggregation; training-side constant/prevalence baselines; RSS development reference map | final evaluation; layout selection from final outcomes |
| Development validation | frozen upstream validation RPs | component early stopping and gates; AP-Twin layout reward; RL/baseline development; one-swap sanity; layout selection | any confirmatory claim; post-final adaptation |
| Final evaluation | authors' official test RPs | one-time evaluation of frozen layouts and original controls, plus the prespecified frozen production-component diagnostic at original measured AP coordinates, after the complete freeze | fitting, early stopping, parameter selection, seed choice, optimizer stopping, layout selection, rescue, adaptation |
| Prior evidence | preserved upstream reports/checkpoints/outcomes | protocol justification, code equivalence, limitation context | fresh confirmation or active outcome-driven selection |

All repeated scans belonging to an AP–RP identity remain in one RP role. AP–RP rows and repeated scans are not independent environment units.

## Development use

Component models use all usable original AP identities in the environment. AP identity is excluded from the feature vector. Subtrain targets enter gradient fitting; validation targets may drive only early stopping and the prespecified component gate. The frozen validation RPs also form the optimizer-development query population. This is intentionally a development population; no validation outcome is presented as final evidence.

The candidate coordinate inventory is derived only from the union of subtrain and validation RP coordinates plus verified original AP coordinates. Candidate membership uses coordinates, not RSS/RTT outcomes.

RSS development scoring uses subtrain RPs as reference fingerprints and validation RPs as queries. RTT and hybrid development scoring use the same validation query RPs. The official test is not used to define candidate coordinates.

## Final use

Before final access, freeze and hash:

- raw-source identities and exact RP membership for all roles;
- candidate coordinates, AP counts, and coordinate scales;
- vector floorplan and 19-feature implementation;
- all production component checkpoints and ensemble rules;
- availability states, tie/failure rules, and generated candidate predictions;
- positioning algorithms and inherited parameters;
- layout scorer and cache semantics;
- RL and comparator code/configuration/seeds/stopping rules;
- exact-versus-nonexact tractability classification;
- all development-selected layouts, including every seed-specific layout;
- the three production-component diagnostic definitions and executable computation;
- final accessor allowlist, output schema, and first-access ledger.

Only then may official-test coordinates and measurements be opened. Final RSS reference fingerprints use all development RPs; official-test RPs are queries. At original measured AP coordinates, the frozen production components additionally report RSS conditional-magnitude RMSE, RTT conditional-magnitude RMSE, and four-state joint-availability multiclass log loss. No final outcome or diagnostic can trigger a new run, alternate layout, parameter change, seed choice, exclusion, repair, rescue, or model replacement.

## Evidence status

The official test set is prospectively held out from E003 optimization but previously examined in the companion study. It can support a within-branch development-to-heldout-RP comparison under the frozen surrogate. It cannot support a claim of newly unseen independent replication.

The experiment remains virtual at relocated coordinates. Measured final data diagnose only the original deployed topology and frozen production components at observed AP coordinates. They do not provide relocated-coordinate radio or positioning truth, and the component diagnostics do not change the primary positioning endpoint.

## Operational isolation

The implementation must enforce path-deny and schema-deny controls before component fitting. Development code must not resolve official-test paths. A separate final accessor is assigned only after the complete freeze, logs first access by environment/file, and exposes no mutation or tuning entry point. Any premature final-value access is a validity-critical deviation requiring documented methodological review.
