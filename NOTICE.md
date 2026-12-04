# Third-party attribution

## AP-Twin companion software

This repository incorporates material from the AP-Twin radio prediction repository:
https://github.com/mahmoud-elsanhoury/aptwin_wifi_rss_rtt

Companion repository version: `8d5b92f31dbbb7a09acb2d14bae29af9bf76964a`.

The upstream software is distributed under the MIT License, copyright (c) 2026 Mahmoud Elsanhoury. Retain the original copyright and permission notice in LICENSE.

## Source measurement datasets

The source datasets are attributed to Xu Feng, Khuong An Nguyen and Zhiyuan Luo (Royal Holloway University of London). Both version-specific Zenodo records were published on 11 June 2024 and specify the Creative Commons Attribution 4.0 International licence (CC BY 4.0).

1. Feng, X., Nguyen, K. A., & Luo, Z. (2024). *WiFi RTT RSS dataset for indoor positioning* [Data set]. Zenodo. https://doi.org/10.5281/zenodo.11558192
2. Feng, X., Nguyen, K. A., & Luo, Z. (2024). *WiFi RSS & RTT dataset with different LOS conditions for indoor positioning* [Data set]. Zenodo. https://doi.org/10.5281/zenodo.11558792

Licence: https://creativecommons.org/licenses/by/4.0/

Official metadata was retrieved from the Zenodo API on 3 December 2026:
- https://zenodo.org/api/records/11558192
- https://zenodo.org/api/records/11558792

## Associated publications requested by the dataset creators

- Feng, X., Nguyen, K. A., & Luo, Z. (2023). WiFi round-trip time (RTT) fingerprinting: an analysis of the properties and the performance in non-line-of-sight environments. *Journal of Location Based Services*, 17(4), 307–339. https://doi.org/10.1080/17489725.2023.2239748
- Feng, X., Nguyen, K. A., & Luo, Z. (2024). A Wi-Fi RSS-RTT Indoor Positioning Model Based on Dynamic Model Switching Algorithm. *IEEE Journal of Indoor and Seamless Positioning and Navigation*, vol. 2, pp. 151–165. https://doi.org/10.1109/JISPIN.2024.3385356
- Feng, X., Nguyen, K. A., & Luo, Z. (2023). A dynamic model switching algorithm for WiFi fingerprinting indoor positioning. *2023 13th International Conference on Indoor Positioning and Indoor Navigation (IPIN)*, 1–6. https://doi.org/10.1109/IPIN57070.2023.10332521

## Adaptations

AP-Twin uses the source measurements and spatial information to derive geometry-level and floorplan-aware features, grouped development partitions, radio predictions, positioning estimates, sensitivity analyses and model-based layout optimization results. These derived materials are not the original unmodified datasets. The original official training/test roles are retained in the experiments; development fitting and validation are subdivisions of the official training data.

The source dataset creators are credited for their original work; no endorsement of AP-Twin or its results is implied.

See DATA_LICENSE.md for the licensing scope. This notice does not grant rights over independently copyrighted assets or external software dependencies.
