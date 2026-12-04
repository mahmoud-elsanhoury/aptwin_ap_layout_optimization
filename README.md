# AP-Twin: Floorplan-Aware Wi-Fi Positioning and Access Point Layout Optimization

[![DOI](https://img.shields.io/badge/DOI-Zenodo-blue)](https://doi.org/10.5281/zenodo.24823184)
[![MIT](https://img.shields.io/badge/Software-MIT-green)](LICENSE)
[![CC BY 4.0](https://img.shields.io/badge/Data-CC_BY_4.0-orange)](DATA_LICENSE.md)
[![Python](https://img.shields.io/badge/Python-3.12-blue)](environments/)


AP-Twin is a measurement-trained digital twin framework for indoor Wi-Fi positioning and access point (AP) planning. It predicts received signal strength (RSS) and round-trip time (RTT) for AP–reference point (RP) links from spatial coordinates and floorplan information. These predictions support the evaluation of alternative AP layouts without repeating a physical measurement campaign for every candidate layout.

This repository accompanies **AP-Twin: Enhancing Indoor Wi-Fi Positioning Accuracy Through Floorplan-Aware RSS/RTT Prediction and Access Point Layout Optimization**, by Hafiz M. Asif, Mahmoud Elsanhoury, Naser Tarhuni and Waseem Iqbal. It extends the [AP-Twin radio prediction framework](https://github.com/mahmoud-elsanhoury/aptwin_wifi_rss_rtt).

**Reproduction package:** [Zenodo supplement (version-specific record)](https://doi.org/10.5281/zenodo.24823184)

## Cite this work

> [!IMPORTANT]
> Please cite the accompanying AP-Twin manuscript, supplementary research materials and original datasets when using this repository.

### BibTeX

```bibtex
@unpublished{AsifAPTwinLayout,
  author = {Hafiz M. Asif and Mahmoud Elsanhoury and Naser Tarhuni and Waseem Iqbal},
  title = {AP-Twin: Enhancing Indoor Wi-Fi Positioning Accuracy Through Floorplan-Aware RSS/RTT Prediction and Access Point Layout Optimization},
  note = {Manuscript}
}
```

### IEEE citation

H. M. Asif, M. Elsanhoury, N. Tarhuni, and W. Iqbal, "AP-Twin: Enhancing Indoor Wi-Fi Positioning Accuracy Through Floorplan-Aware RSS/RTT Prediction and Access Point Layout Optimization," manuscript.

---

## Overview and research scope

- **Predictive fidelity:** floorplan-aware RSS/RTT prediction and validation of models suitable for virtual AP relocation.
- **Decision fidelity:** RSS fingerprinting, RTT multilateration, hybrid positioning, individual and pairwise AP removal, and feature ablation.
- **Optimization utility:** single-AP relocation, link availability and robustness analysis, and joint AP layout optimization by exhaustive one-swap search, local search, random search, maskable proximal policy optimization (PPO) and exact enumeration where tractable.

## Scientific framework

![AP-Twin framework](assets/figures/aptwin_framework.jpg)

*Predictive fidelity, decision fidelity and optimization utility across six indoor environments.*

*Floorplans reconstructed for AP-Twin based on the geometry documented by Feng, Nguyen and Luo (2024): [Dataset I](https://doi.org/10.5281/zenodo.11558192) and [Dataset II](https://doi.org/10.5281/zenodo.11558792).*

## Experimental configuration

| Parameter | Specification |
|---|---|
| Environments | Apartment, building, corridor, lecture theatre, office, office2 |
| Positioning modalities | RSS, RTT and hybrid |
| Joint optimization evaluation | 17 environment-modality combinations |
| Radio prediction features | 19 geometry and floorplan features |
| Regression model | Five-seed XGBoost ensemble |
| Random seeds | 11, 22, 33, 44, 55 |
| Optimization methods | Exhaustive one-swap, random search, local search, maskable PPO and exact enumeration where tractable |
| Primary positioning metric | RMSE |

See the [evaluation protocols](provenance/REPRODUCTION_REQUIREMENTS.md) for methodological details and limitations.

## Main results

Across six indoor environments, joint layout optimization reduced model-predicted positioning RMSE by up to 77% for hybrid positioning, 76% for RTT and 74% for RSS, relative to AP-Twin predictions at the original AP coordinates. At least one validation-selected layout improved positioning in 16 of 17 evaluated environment–modality combinations. At least one joint method outperformed exhaustive single-AP relocation in 12 of 17 combinations. Local and random search improved positioning in 14 of 17 cases each; PPO improved it in 12.

The 19-feature relocation-compatible radio model achieved scenario-macro RSS and RTT prediction RMSEs of 3.586 dB and 0.835 m, respectively. In the individual relocation study, sensitivity-guided relocation improved positioning relative to both original-layout references in three of five evaluated environments.

These results describe model-based evaluation on held-out RPs, not physical measurements after relocation. The individual and joint relocation studies use different evaluation protocols.

![Optimized AP layouts](assets/figures/optimized_ap_layouts.jpg)

*Original and optimized AP layouts with held-out hybrid RSS/RTT positioning RMSE across six indoor environments.*

*Floorplans reconstructed for AP-Twin based on the geometry documented by Feng, Nguyen and Luo (2024): [Dataset I](https://doi.org/10.5281/zenodo.11558192) and [Dataset II](https://doi.org/10.5281/zenodo.11558792).*

## Repository structure

| Directory | Contents |
|---|---|
| [`ap_sensitivity_analysis/`](ap_sensitivity_analysis/) | Positioning, AP removal, feature ablation, virtual relocation, link availability and experimental results |
| [`joint_layout_optimization/`](joint_layout_optimization/) | Joint layout optimization, trained radio models, selected layouts and evaluation notebooks |
| [`interface/`](interface/) | Data preparation and supplementary material access |
| [`environments/`](environments/) | Software environments and compute instructions |
| [`provenance/`](provenance/) | Reproducibility reports, input specifications and checksums |
| [`tools/`](tools/) | Verification and experiment preparation utilities |

See the [experiment index](provenance/EXPERIMENT_INDEX.md) for the identifiers used in filenames and configuration records.

## Getting started

The included result tables and plotting inputs can be examined directly. Use Python 3.12 to install the lightweight analysis dependencies and verify the included results. Run the following from the repository root (Linux/macOS):

```sh
python3 -m venv ../aptwin-analysis-venv
source ../aptwin-analysis-venv/bin/activate
python -m pip install -r ap_sensitivity_analysis/requirements-fast.txt
python -B ap_sensitivity_analysis/scripts/verify_analysis_files.py
python -B ap_sensitivity_analysis/scripts/test_publication_assets.py -v
```

On Windows, use `python` instead of `python3` if needed and activate the environment with `..\aptwin-analysis-venv\Scripts\Activate.ps1`. This release preserves the same file bytes on Windows and other systems. These checks verify included files and selected scientific properties; they do not train models or repeat the layout search. For regenerating the included analysis figures and tables, see the [positioning and AP sensitivity guide](ap_sensitivity_analysis/README.md).

The companion repository provides dataset preprocessing and feature extraction. To obtain the version used by this study:

```sh
git clone --config core.autocrlf=false https://github.com/mahmoud-elsanhoury/aptwin_wifi_rss_rtt.git ../aptwin_wifi_rss_rtt
git -C ../aptwin_wifi_rss_rtt checkout --detach 8d5b92f31dbbb7a09acb2d14bae29af9bf76964a
python interface/check_upstream.py ../aptwin_wifi_rss_rtt
```

## Experiments and reproducibility

| Analysis | Instructions and results |
|---|---|
| Positioning, AP removal and feature ablation | [Experiment guide](interface/CP_WORKSPACE.md) · [Results](ap_sensitivity_analysis/canonical/outputs/) |
| Individual AP relocation and link availability | [Implementation guide](ap_sensitivity_analysis/README.md) · [Results](ap_sensitivity_analysis/canonical/outputs/) |
| Joint AP layout optimization | [Notebook and model guide](joint_layout_optimization/README.md) · [Held-out results](joint_layout_optimization/e003_held_out_results/results/) |
| Experiment environments and data | [Data and execution interface](interface/README.md) · [Compute environment](environments/E003_PORTABLE_EXECUTION.md) |

The individual and pairwise AP removal analyses reproduced all nine result tables exactly in the recorded Windows/Python environment. Positioning fidelity and feature ablation were reproduced on Linux, with small numerical differences and no changes in positioning success/failure flags or the feature-ablation fidelity summary. The joint optimization evaluation reproduced 18 tables exactly and four within documented numerical tolerances. The single-AP relocation evaluation reproduced five tables from the saved positioning estimates.

Checksum-validated experiment reproduction requires the exact experiment source files, corresponding inputs, software environment and supplementary materials. The supplementary research materials are deposited on [Zenodo](https://doi.org/10.5281/zenodo.24823184). Verify that the downloaded supplement’s package names and SHA-256 checksums match the repository indexes. Request the original source only for exact routes that still require protected original identities. See the [reproduction requirements](provenance/REPRODUCTION_REQUIREMENTS.md), [AP removal evaluation](provenance/AP_REMOVAL_REPRODUCTION_REPORT.md) and [joint optimization evaluation](provenance/E003_REPRODUCTION_REPORT.md). A complete independent model-training and layout-search run has not been verified using this distribution. The reproduction requirements also describe the evaluation protocols, model-comparison limitations and test-data usage.

## Dataset attribution

The source RSS/RTT measurements are provided by Xu Feng, Khuong An Nguyen and Zhiyuan Luo under CC BY 4.0:

- [WiFi RTT RSS dataset for indoor positioning](https://doi.org/10.5281/zenodo.11558192)
- [WiFi RSS & RTT dataset with different LOS conditions for indoor positioning](https://doi.org/10.5281/zenodo.11558792)

See [data acquisition](ap_sensitivity_analysis/DATA_ACQUISITION.md) and [attribution](NOTICE.md) for the source publications and usage information.

When using this implementation, please cite the accompanying AP-Twin manuscript, the companion framework and the source datasets. Publication identifiers can be added when assigned.

## Licence

See [LICENSE](LICENSE) for the software licence and [DATA_LICENSE.md](DATA_LICENSE.md) for data and other research materials.
