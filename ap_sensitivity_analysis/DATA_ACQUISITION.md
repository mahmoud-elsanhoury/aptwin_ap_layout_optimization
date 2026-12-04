# Third-party dataset acquisition

## Authoritative records

The study uses two records by Xu Feng, Khuong An Nguyen, and Zhiyuan Luo:

1. **WiFi RTT RSS dataset for indoor positioning**  
   DOI: <https://doi.org/10.5281/zenodo.11558192>  
   Scenarios used here: Building, Office, and Apartment.

2. **WiFi RSS & RTT dataset with different LOS conditions for indoor positioning**  
   Version DOI: <https://doi.org/10.5281/zenodo.11558792>  
   Concept DOI: <https://doi.org/10.5281/zenodo.11558791>  
   Scenarios used here: Corridor, Lecture Theatre, and Office2.

The authoritative Zenodo metadata was confirmed on 2026-12-03. Both records were
open access and reported licence identifier `cc-by-4.0`. Users remain
responsible for following the licence and citing the source records.

## Why the raw files are not bundled

The lightweight figure and table reproduction workflow uses supplied result files. Download source measurements directly from the authoritative records for experiments that require them.

## Expected workspace structure

After downloading and extracting the source data, normalize filenames to the
following project structure without altering file contents:

```text
data/
  first_batch/
    database_apartment_train.csv
    database_apartment_test.csv
    database_building_train.csv
    database_building_test.csv
    database_office_train.csv
    database_office_test.csv
  second_batch/
    database_corridor_train.csv
    database_corridor_test.csv
    database_lecture_theatre_train.csv
    database_lecture_theatre_test.csv
    database_office2_train.csv
    database_office2_test.csv
```

Verify the files against `data/RAW_DATA_CHECKSUMS.csv` before preprocessing.
The analysis code also expects the verified AP-Twin parent repository to
provide its processed geometry/wall-context artifacts under
`output_csvs/processed_features/` and the vector floorplan representation under
`floorplan_images/corrected/`.

The released configurations and source code preserve the original split,
sentinel, coordinate-scale, feature-order, seed, and evaluation rules. Do not
reconstruct a different split or replace missing artifacts with inferred data.
