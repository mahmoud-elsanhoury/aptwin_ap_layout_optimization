# Methodological Considerations

These corrections record the methodological decisions supported by the CP0
readiness assessment. The original report, `checkpoint_reports/CP_0_readiness.md`,
is retained as a provenance reference and is not included in this release.

The methodological rules remain applicable to subsequent work. Statements
explicitly limited to the initial positioning or existing-link stages do not
prohibit later retraining or experiments when those are separately specified.

## 1. Analysis level

- Use geometry-level data as the primary analysis level for the new study.
- Do not use the defective published row-level Table III or row-level CDF as baselines for the new research.

## 2. Coordinate units

- Preserve the original AP-Twin AP and RP grid coordinates unchanged for compatibility with the existing AP-Twin data, features, predictions, and other artifacts.
- Create a separate physical-coordinate representation for positioning by multiplying both coordinate axes by the applicable scenario-specific scale factor.
- Use the following CP0-verified scale factors:

| Scenario | Grid-to-metre scale |
|---|---:|
| Building | 0.600 m per grid unit |
| Office | 0.455 m per grid unit |
| Apartment | 0.480 m per grid unit |
| Theatre | 0.600 m per grid unit |
| Corridor | 0.600 m per grid unit |
| Office2 | 0.600 m per grid unit |

- Calculate all position estimates and positioning errors in the separate physical-coordinate representation and report them in metres.
- Do not reinterpret or overwrite the original AP-Twin grid-coordinate fields as metres.

## 3. Modality-specific validity

- Treat RSS and RTT independently.
- Do not rely blindly on the existing jointly-valid geometry tables when their joint filter discards an otherwise valid measurement from one modality.
- Construct modality-specific, geometry-level positioning inputs from the verified training and validation data.
- Preserve the original sentinel rules:
  - RSS is valid under the original rule when it is greater than the `-200 dBm` sentinel.
  - RTT is valid under the original rule when its raw value is below the `100000 mm` sentinel; retained RTT values are converted from millimetres to metres as in the original pipeline.
- For range-based RTT positioning, nonpositive RTT values are physically unusable and must not enter the ranging solver.
- Apply the nonpositive-RTT rule consistently to measured RTT and AP-Twin-predicted RTT.
- Introduce no additional empirical validity threshold.

## 4. Link availability

- Existing AP-Twin prediction files contain predictions only for available existing links.
- The initial measured-versus-twin positioning analysis is therefore conditional on the available-link domain.
- Do not claim that AP-Twin predicts link visibility.
- Define the common structural link domain from links for which the AP-Twin prediction artifact and corresponding measured observation both exist. Within that fixed domain, apply the same modality-specific physical-validity rules independently to measured and twin values. Do not remove a link merely because the twin produces an invalid/nonphysical prediction; record such cases as twin-side unusable observations or positioning failures.

## 5. Method selection

- Select and calibrate positioning methods using measured validation data only.
- AP-Twin predictions must not influence which positioning algorithm is chosen.
- Keep all official test data and official test predictions untouched until the complete positioning pipeline, including all method choices, parameters, validity handling, and failure handling, is frozen.

## 6. Positioning feasibility

- Do not introduce an arbitrary minimum AP-count threshold.
- Let the positioning estimator determine whether a solution is identifiable and numerically feasible from the available inputs.
- Report failed estimates separately rather than replacing them with an arbitrary large positioning error.

## 7. Existing AP-Twin artifact

- Use the validation-selected XGB wall-context seed-22 model representation as
  the deterministic twin artifact for positioning-fidelity evaluation.
- Validation predictions may be used only for validation-side development;
  once the positioning pipeline is frozen, official-test evaluation uses the
  corresponding seed-22 geometry test prediction artifact.
- Do not use these AP-Twin predictions to select the positioning algorithm.

## 8. Missing artifacts

- The missing fitted AP-Twin models and LAMS banks do not block the initial positioning and existing-link sensitivity stages, because those stages can use the verified existing-link prediction artifacts.
- Do not retrain or reconstruct AP-Twin models for the initial positioning and
  existing-link sensitivity stages. Later unseen-AP experiments may retrain the
  frozen model specification only under an explicit experimental protocol.
