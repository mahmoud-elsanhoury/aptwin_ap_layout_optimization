# Scientific implementation notes

- Keep training, validation, and designated test roles separate. Do not select
  models, seeds, APs, candidate positions, or stopping rules from test results.
- Convert coordinates to metres only where the positioning method requires
  them. Preserve the radio feature coordinates, population membership and
  modality validity rules specified in the experiment configuration.
- Run the same positioning pipeline for measured and predicted inputs. Report
  positioning failures separately; do not impute observations or penalize
  failures with artificial errors.
- Preserve repeats and identifiers used for scientific accounting. Keep per-link,
  per-RP, per-scenario and equal-weight scenario summaries distinct.
- Check scientific inputs by their recorded hashes and retain fixed settings.
  Publication checksums verify the public files, not a byte-exact original run.
- Verify representative mixed, tied, undefined and unavailable outcomes.
