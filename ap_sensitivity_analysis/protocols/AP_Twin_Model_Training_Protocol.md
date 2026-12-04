# AP-Twin Model Training Protocol

## Purpose

This document defines the permanent training and retraining protocol for models used in the AP-Twin project.

It defines **how models are trained**, not **which models or experiments should be performed**.

The experiment configuration determines the model, data, features, hyperparameters, and experiment objective.

Model architectures, hyperparameter tuning, regularization, dropout, thresholds, and experimental settings must follow the prespecified experimental configuration.

---

## 1. Data isolation

Preserve the specified train/validation/test separation.

- Training data are used for model fitting.
- Validation data are used only for specified model selection, early stopping, calibration, and development decisions.
- Official test data must not influence training, preprocessing, tuning, hyperparameters, early stopping, model selection, seed selection, or stopping decisions.

Any learned preprocessing operation, including scaling, normalization, feature statistics, or transformations, must be fitted using the authorized training side only.

For unseen-AP experiments, all links belonging to the held-out AP must be excluded from model fitting and from any preprocessing statistics learned from the fitting data.

---

## 2. Fixed stochastic repetitions

Use the established AP-Twin seed set:

```text
11, 22, 33, 44, 55
```

These seeds are experimental repetitions, not hyperparameters.

Do not:

- add or remove seeds after inspecting results;
- select the seed with the best test performance;
- replace a failed seed with another seed merely to obtain the expected number of successful runs.

For stochastic models, retain the results of every specified seed and report the appropriate aggregate, normally mean and standard deviation across seeds.

If a method is genuinely deterministic and the seed does not affect training, repeated identical runs must not be presented as independent experimental evidence.

---

## 3. Reproducibility controls

Where applicable, seed:

- Python;
- NumPy;
- PyTorch CPU;
- PyTorch CUDA;
- DataLoader or worker randomness;
- model-specific random-number generators.

Use deterministic implementations where reasonably supported.

Record unavoidable sources of nondeterminism when they materially affect reproducibility.

Reproducibility should be targeted within the recorded software and hardware environment. Do not claim universal bitwise reproducibility across different library versions, operating systems, GPU architectures, or hardware platforms.

---

## 4. Frozen training configuration

Training follows the prespecified model configuration for each experiment.

Relevant settings may include:

- feature set and feature order;
- architecture;
- loss function;
- optimizer;
- learning rate;
- batch size;
- maximum epochs or boosting rounds;
- dropout, if the specified model uses dropout;
- weight decay or other regularization, if predefined;
- early-stopping metric;
- early-stopping patience;
- scheduler settings;
- model-specific parameters.

Settings are not changed in response to observed results. Any methodological change is evaluated under a separate prespecified protocol.

Dropout is not a universal requirement. Use it only when it is part of the specified model configuration.

During ordinary inference, dropout must be disabled unless the specified experiment explicitly requires stochastic inference.

---

## 5. Validation and early stopping

Early stopping, when used, must depend on validation data only.

The final model state for a training run must correspond to the specified validation criterion, normally the best validation checkpoint rather than the last training epoch or boosting round.

For each run, retain at least:

- best validation metric;
- best epoch or boosting iteration;
- final stopping epoch or iteration;
- training and validation history required to audit the run.

For XGBoost and similar iterative models, ensure prediction uses the specified best iteration or restored best model rather than unintentionally using later boosting rounds.

---

## 6. Checkpointing and interruption recovery

Long-running iterative training should support recovery from interruption when practical.

Maintain two distinct artifacts:

- **best checkpoint:** model state corresponding to the best specified validation result;
- **latest resumable checkpoint:** most recent recoverable training state.

A resumable neural-training checkpoint should contain, where applicable:

- model state;
- optimizer state;
- learning-rate scheduler state;
- mixed-precision scaler state;
- completed epoch;
- best validation metric;
- best validation epoch;
- early-stopping state;
- random-number-generator states;
- seed;
- model configuration identity;
- data/split identity.

Resume training only when the checkpoint is compatible with the current experiment configuration and data.

If compatibility cannot be established, stop rather than silently continuing a different experiment.

For non-neural iterative models such as XGBoost, use the library's supported continuation or checkpoint mechanism when interruption recovery is required.

Temporary resumable checkpoints and final archived model artifacts must be treated separately.

---

## 7. Model and seed selection

Never select a model or seed using official-test performance.

If one representative seed/model is required for deterministic downstream use, apply the already-specified validation-side selection rule.

For the existing AP-Twin workflow, use the established validation-based representative-seed rule where applicable.

Preserve the results of all specified seeds even when a representative model is selected.

The representative model must not replace multi-seed aggregate reporting when multi-seed reporting is scientifically required.

---

## 8. Final model and test evaluation

Official-test evaluation is performed only after:

- training configuration is frozen;
- preprocessing is frozen;
- model-selection rules are frozen;
- early-stopping behaviour is frozen;
- representative-model rules are frozen.

Inspection of the held-out results does not trigger retraining or model changes within this evaluation.

Any such new experiment must remain clearly separated from the previous frozen test evaluation.

---

## 9. Minimum provenance

For each training experiment, save only the information needed to reproduce and audit the run.

At minimum, where applicable, retain:

- specified configuration;
- model family and representation;
- seed;
- train/validation/test split identity;
- feature order;
- preprocessing identity;
- software/library versions;
- execution command;
- best validation metric and iteration;
- training history;
- final model or required checkpoint;
- required predictions and metrics;
- relevant data/configuration hashes or equivalent provenance identifiers.

---

## 10. Failure handling

Training failures must remain visible.

Do not:

- fabricate successful runs;
- silently substitute another seed;
- alter hyperparameters to rescue a failed run;
- extend training merely because the result is poor;
- suppress non-convergence;
- replace failed outputs with expected values.

Ordinary implementation errors may be fixed and the same specified experiment rerun.

A run that changes the scientific training protocol is a separate experiment, not a reproduction of the original run.

---

## 11. Precedence

This document defines the default model-training behaviour for the AP-Twin project.

Use this document with the experiment configurations and the [coding conventions](scientific_implementation_notes.md).

If an specified experiment requires a scientifically justified exception to this training protocol, the exception must be explicit and limited to that experiment.

Scientific correctness and the specified experiment methodology take precedence over convenience.
