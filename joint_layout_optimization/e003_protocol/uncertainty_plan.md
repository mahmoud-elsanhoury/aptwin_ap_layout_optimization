# E003 uncertainty and repetition plan

This document records the initial experimental specification. The executed fixed-request budget and final evaluation scope are described in the joint optimization implementation guide.

## Independent and repeated units

The environment is the scientific unit. The six named environments are a fixed finite set, not a random sample of buildings. RPs are nested spatial evaluation locations. AP–RP rows and repeated scans are nested measurements. RL seeds and XGBoost seeds are repeated computational realizations, not independent environments.

No inferential interval to a larger building population is planned. Per-environment results, all six environment values, and equal-environment descriptive macro-summaries are the admissible summaries.

## Separated uncertainty sources

### AP-Twin training variability

Five fixed seed members (11, 22, 33, 44, 55) are fitted for each shared six-environment RSS/RTT magnitude component and for each environment-specific availability component. The production result uses their deterministic ensemble. At each frozen selected layout, matched seed-index component bundles are scored as a sensitivity diagnostic. Their range and individual values are reported; they are not treated as confidence draws or optimized separately.

After the complete pre-final freeze, official-test RSS/RTT conditional-magnitude RMSE and joint-availability multiclass log loss at original measured AP coordinates are reported as fixed production-component diagnostics only. They create no new repetition, interval, selection, or adaptation rule.

### RL seed variability

Maskable PPO and random search use the same five fixed seeds. Preserve every seed-specific best development layout, endpoint, oracle-request trace, and final evaluation. The development-best seed-specific layout is selected prospectively as the representative before final access. Report all five values plus median and range; do not construct a confidence interval from five seeds.

### Finite-RP variability

All RPs in each frozen role are retained. RMSE, median, P95, and success rate describe those complete finite RP sets. RPs are spatially related and no iid bootstrap, significance test, or conventional confidence level is introduced.

### Link-availability uncertainty

The primary environment uses the unique maximum of the five-member mean four-state probability. Report member disagreement, mean-probability entropy, and exact decision ties only as diagnostics at frozen selected/origin layouts. Do not sample availability states or tune a probability threshold. The absence of relocated-coordinate truth remains a structural limitation.

### Structural virtual-relocation uncertainty

Multi-AP predictions compose per-link XGBoost outputs and do not model AP–AP interaction, correlated visibility changes, mounting constraints, or physical relocation effects. This uncertainty is not converted into an error bar. It limits the claim to the frozen surrogate.

## Runtime and matched search effort

Every individual computational job has the existing six-hour operational cap. It is not a scientific threshold. Interrupted jobs may resume from a hash-verified checkpoint until cumulative active computation reaches the cap. Roihu is the execution platform: interactive allocations/Jupyter are development-only, while all production fitting, optimizer runs, tractable exhaustive search, and final evaluation are scripted reproducible jobs.

For each environment–modality stratum, derive a common oracle-request comparison point only after all five complete PPO and random-search runs finish: the minimum completed request count across those ten runs. This depends only on execution counts, not objective values. Best-so-far performance is compared at that prefix. A deterministic method may be carried forward only after certified domain exhaustion or a complete neighbourhood scan establishes local optimality; a failed or time-truncated method is not silently extrapolated.

No additional repeats are added because results look unstable or unfavourable. Infrastructure failures are rerunnable only from the last integrity-verified checkpoint and do not authorize changing seeds or methods.

## Exact-search uncertainty

Complete enumeration yields a deterministic development optimum and global regret. A resource/timing preflight may classify it tractable only from the frozen domain size, the actual frozen scorer, the actual Roihu allocation/resources intended for execution, and the six-hour cap. If complete enumeration is not certified and completed, no global optimum or global regret is claimed. The certified-optimum gap is nonnegative and zero/equality is best; outperforming the optimum is not a criterion. No heuristic bound is introduced.

## Final-result interpretation

An RMSE decrease cannot by itself support improvement when success populations differ. The frozen improvement rule requires no higher failure count and lower RMSE on the pairwise common-success final RPs. Strict equality is retained as a tie. Mixed endpoint directions remain mixed.

No seed, environment, modality, AP cardinality, failed RP, or selected layout may be removed after final access.

The supplied final positioning tables evaluate one development-selected representative per method and stratum. The all-seed held-out positioning evaluation and held-out four-state availability loss specified in the initial plan were not located in the reviewed result set.
