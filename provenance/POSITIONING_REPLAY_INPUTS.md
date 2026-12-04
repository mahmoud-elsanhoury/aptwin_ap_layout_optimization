# Positioning and AP Removal: Evaluation Inputs

The three processed input files below are required for reproduction of the positioning and AP removal analyses. Their SHA-256 digests match the experiment manifests.

- `output_csvs/processed_features/geometry_test.csv` (CP2, CP3, CP4, CP5) — SHA-256 `a221b731ac0833ba9c2dbc3e51285f0f9321560370ea0c8064baabfe0fe4de0f`. Defines the held-out RP/AP identities, coordinates and link keys used to validate the predictions and establish the official test population.
- `output_csvs/predictions/xgb_wall_context_seed22_geometry_test_predictions.csv` (CP2, CP3, CP4, CP5) — SHA-256 `b892fe522bf5d94ca3f1cc4c86fde15dd56cada4c13f3a99eee666487f25b4f8`. Provides the wall-context seed-22 RSS/RTT predictions for positioning and AP removal. CP4 also uses it to verify that both representations cover the same links and measured targets.
- `output_csvs/predictions/xgb_geom_only_seed22_geometry_test_predictions.csv` (CP4) — SHA-256 `d67e282570923ca3bf525d206b9cad07a7f20a17d38324e2b84d79233573842c`. Provides geometry-only seed-22 RSS/RTT inputs for the CP4 representation comparison.

The files have sizes of 305,545 bytes (geometry test), 295,526 bytes (wall-context predictions) and 290,699 bytes (geometry-only predictions), respectively. The wall-context representative-prediction alias has the same expected SHA-256; if required, an exact-byte copy of the file can supply that alias.

The input archive `cp2_cp5_positioning_replay_inputs.tar.gz` contains these three files; its checksum is recorded in `cp2_cp5_input_sha256sums.txt`. The six official-test measurement CSVs and earlier positioning artifacts are also required. See the [experiment setup](../interface/CP_WORKSPACE.md) and [reproduction report](AP_REMOVAL_REPRODUCTION_REPORT.md). Access to the supplementary inputs is described in [data availability](REPRODUCTION_REQUIREMENTS.md).
