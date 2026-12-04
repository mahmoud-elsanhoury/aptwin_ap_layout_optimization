# Scientific Results Index

This directory indexes numerical results from the positioning, AP sensitivity and virtual relocation experiments. Values are taken from the corresponding CSV and JSON files, with documented deterministic transformations where applicable.

- `canonical_source_registry.csv`: source files, result types and checksums.
- `result_evidence_matrix.csv`: numerical values, experiment population, source path and interpretation.
- `claim_evidence_limitation_matrix.csv`: scientific comparisons, supporting results and limitations.
- `evidence_hierarchy.csv`: distinction between held-out evaluation, validation, conditional simulation and methodological evidence.

For quantitative comparisons, use the result file identified by `authoritative_source`. Preserve ties, undefined correlations, unavailable cases and positioning failures. The geometry-level XGBoost wall-context results are the appropriate reference; the earlier row-level table and CDF are not valid baselines. For Apartment RTT, use the corrected fixed-14-RP comparison. The 19-feature relocation-compatible model excludes the two raw LOS inputs; the 21-feature model is not defined at arbitrary AP coordinates.

The single-AP held-out evaluation has mixed results. Link availability and subsequent conditional simulations do not replace that evaluation or provide independent physical validation. All virtual-relocation conclusions are limited to the specified models and environments.
