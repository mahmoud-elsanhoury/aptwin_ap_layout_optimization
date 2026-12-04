# AP removal reproduction report

**Date:** 2026-12-03 (Europe/Helsinki)  
**Result:** Both original AP removal scripts completed with exit code 0 on Windows. The five individual-AP tables and the four pairwise tables match the reference results by SHA-256. All **1,395 data rows** matched in the same order, with no numerical or decision differences.

## Scope and input provenance

The evaluations use the checksum-matched experiment source and inputs.

The reproduction used the original individual removal (CP3) and pairwise removal (CP5) scripts. The run manifests are `ap_sensitivity_analysis/outputs/cp3/run_manifest.json` and `ap_sensitivity_analysis/outputs/cp5/run_manifest.json`, relative to the experiment workspace. Before launch, the scripts, listed implementation files, and input checksums were verified against those manifests. This included the geometry test input and the original seed-22 wall-context prediction file. No predictions were regenerated.

Each experiment ran in a separate disposable copy of the experiment workspace. The copy omitted only the output directory belonging to the experiment being run, so a table could not be counted as regenerated unless the script wrote it. The original positioning configuration, frozen baseline estimates, reference map, dependencies, and all other copied files were preserved. The pairwise experiment did not consume the newly regenerated individual-removal outputs. Hash and inventory checks confirmed that the experiment workspace was unchanged after both runs.

## Software and execution

| Component | Replay version | Version match |
|---|---|---|
| Python | 3.12.0, 64-bit | Exact |
| NumPy | 2.2.6 | Exact |
| pandas | 2.2.3 | Exact |
| SciPy | 1.17.1 | Exact |
| Operating system | Windows 11, build 26100 | Replay platform; system libraries and hardware are not pinned by the manifests |

The interpreter was the installed 64-bit Python 3.12.0 executable. The process environment set `PYTHONDONTWRITEBYTECODE=1` and removed any inherited `PYTHONPATH`. The commands below were executed from the `ap_sensitivity_analysis` directory of **different** disposable copies:

**Individual AP removal**

```powershell
python -B experiments/run_cp3_single_ap_sensitivity.py
```

**Pairwise AP removal**

```powershell
python -B experiments/run_cp5_pairwise_ap_removal.py
```

## Reference and reproduced checksums

Paths below are relative to `ap_sensitivity_analysis/outputs/` in the experiment workspace and in each applicable replay copy. Row counts exclude the header. Each regenerated file was hashed during replay and its digest was compared directly to the reference file's digest. The reference hashes and sizes were checked again while preparing this report and matched the supplemental file registry for all nine tables. The regenerated hashes shown here are the digests established by those successful run-time equality checks; the disposable run directories were not accessible for a second checksum pass.

| File | Rows | Bytes | Reference SHA-256 | Regenerated SHA-256 |
|---|---:|---:|---|---|
| `cp3/all_ap_baseline_metrics.csv` | 36 | 3701 | `062b8d774bbbe9f92d8df22d5be5011b4d759d76b08f64f002a876075077bbc0` | `062b8d774bbbe9f92d8df22d5be5011b4d759d76b08f64f002a876075077bbc0` |
| `cp3/measured_twin_ap_ranking_comparison.csv` | 102 | 9791 | `9950882f2c0530b357b142642644dfcfb8a38cf38e2a91d33aa16f2dd4d7c523` | `9950882f2c0530b357b142642644dfcfb8a38cf38e2a91d33aa16f2dd4d7c523` |
| `cp3/per_ap_sensitivity_measured.csv` | 102 | 24593 | `a1b7e57267cbeea8575619de401cec336b56edde400cf294384f6f8a3d591973` | `a1b7e57267cbeea8575619de401cec336b56edde400cf294384f6f8a3d591973` |
| `cp3/per_ap_sensitivity_twin.csv` | 102 | 24147 | `e00f538aa5bc6d2f4f50c93702a21046df2939abcba6952e6c8dc3e689e2e263` | `e00f538aa5bc6d2f4f50c93702a21046df2939abcba6952e6c8dc3e689e2e263` |
| `cp3/rank_agreement_by_scenario_branch.csv` | 18 | 869 | `ab8adf65d56f50a4b8d411b19e58449c27e098a41d411b88825361e7382174bd` | `ab8adf65d56f50a4b8d411b19e58449c27e098a41d411b88825361e7382174bd` |
| `cp5/pairwise_measured_twin_comparison.csv` | 339 | 32600 | `bad7cc7aa1a7ab3f9859ba331bf43f275dd9ba7c3f90212e6ac8db1fcffa446a` | `bad7cc7aa1a7ab3f9859ba331bf43f275dd9ba7c3f90212e6ac8db1fcffa446a` |
| `cp5/pairwise_ranking_fidelity_by_scenario_branch.csv` | 18 | 2011 | `743ea6bff1ba72e04bb1eb36ab3a4bada6809231694ad94460a3f52a50982f67` | `743ea6bff1ba72e04bb1eb36ab3a4bada6809231694ad94460a3f52a50982f67` |
| `cp5/pairwise_sensitivity_measured.csv` | 339 | 45841 | `00b7a48ce9b7b9188df563447bdd9c1b5a44fae288d68dce9174791ea2008ac1` | `00b7a48ce9b7b9188df563447bdd9c1b5a44fae288d68dce9174791ea2008ac1` |
| `cp5/pairwise_sensitivity_twin.csv` | 339 | 44530 | `7cab9d0f25cc552f97785d41f9735c6e696bcf70d1fc2061a9e2afa8274f7320` | `7cab9d0f25cc552f97785d41f9735c6e696bcf70d1fc2061a9e2afa8274f7320` |

## Verification results

- **Baseline safeguards:** Both scripts accepted the frozen all-AP baseline. The shared check in `ap_sensitivity_analysis/experiments/run_cp3_single_ap_sensitivity.py` (lines 138–177) compares RP keys, success flags, and coordinate columns using zero relative tolerance and an absolute tolerance of `1e-12 m`. The original checks were not bypassed or changed.
- **Individual removals:** All five tables and 360 rows matched, including baseline metrics, measured and AP-Twin sensitivities, AP rank values, rank agreement, and positioning failure counts.
- **Pairwise removals:** All four tables and 1,035 rows matched, including measured and AP-Twin sensitivities, ranking eligibility, Spearman correlations, highest-impact pair sets, and failure counts.
- **Decision preservation:** The row-keyed comparison also confirmed identical schemas, row populations, row order, numeric fields, missing values, ties, undefined cases, and decision fields.
- **Remaining failures:** None in the Windows replay. The previously reported Roihu baseline-coordinate verification failure was not retested there. The reported sub-8-micrometre positioning difference on Roihu was not used as a tolerance. These results establish exact reproduction in the tested Windows environment, not cross-platform equality.

This report was prepared from the completed replay verification and read-only reference checksum checks. No further experiment was run and no repository file, configuration, safeguard, or original result was modified.

## Complementary positioning and feature-ablation replay

On 2026-12-03, Roihu job array 3674602 used Python 3.12.14, NumPy 2.2.6, pandas 2.2.3 and SciPy 1.18.1 on Linux x86-64. The positioning-fidelity and feature-ablation scripts completed unchanged. Across their 11 numerical CSVs, five matched exactly as parsed by pandas and six had numerical differences. No byte equality is claimed for the five parsed-value matches. The maximum measured RTT coordinate displacement was 7.5268 micrometres; RSS coordinates matched exactly. No positioning success flags changed. Maximum positioning RMSE difference was 3.25867e-7 m. The feature-ablation sensitivity RMSE-delta difference was at most 1.81731e-5 m and P95-delta difference at most 1.45677e-4 m. The representation sensitivity fidelity table and prediction link-domain audit matched exactly as parsed. No new tolerances were used to certify exact equality.

The other two tasks stopped at the original 1e-12 m baseline-coordinate guard. The subsequent Windows replay above succeeded with matching recorded Python and numerical-library versions. The precise cause of the platform/environment discrepancy was not isolated.

The reference table hashes, sizes and row counts in this report were independently cross-checked against the experiment records and supplementary file registry. The regenerated hashes are the recorded runtime results; the regenerated files were not available for a second hash pass. The commands use the specified Python environment with the interpreter on PATH.
