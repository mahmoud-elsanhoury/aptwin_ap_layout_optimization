# Data and reproduction tools

The loaders verify SHA-256 for each downloaded package and file. Checks of
exact scientific inputs and restrictions on held-out data still apply.

Run these examples from the release root (change the example paths to where
the files are stored):

~~~sh
python -B interface/restore_positioning_results.py --archives /path/to/supplement --all --verify-only --allow-saved-results
python -B interface/restore_positioning_results.py --archives /path/to/supplement --checkpoint cp1 --destination /path/to/new-results --allow-saved-results
python -B interface/prepare_training_inputs.py /path/to/supplement/aptwin_training_validation_inputs.zip --verify-only
python -B interface/prepare_cp_workspace.py /path/to/new-workspace --inputs /path/to/supplement/aptwin_training_validation_inputs.zip
~~~

The CP workspace check verifies the frozen CP1 input bytes and excludes
held-out measurements and predictions. It does not train a model. See
[Positioning and AP removal](CP_WORKSPACE.md) for replay inputs and limits.

## E003 layout search and held-out inputs

For each command, use a separate disposable workspace outside this repository.
Create an empty `.aptwin_reproduction_workspace` file at that workspace root.
For the public-file route, copy
[`e003_layout_optimization.ipynb`](../joint_layout_optimization/e003_layout_optimization.ipynb)
to the workspace root. In the held-out evaluation workspace, also copy
[`selected_layouts.json`](../joint_layout_optimization/e003_held_out_results/selected_layouts.json)
without editing it to `e003_held_out_results/selected_layouts.json` relative to
that root. The exact-source route uses the original notebook and layout paths
listed in the [E003 file index](../provenance/replay_file_index.csv). The
supplement input file index maps package paths to their replay paths.

~~~sh
python -B interface/restore_e003_inputs.py layout-search /path/to/supplement/e003_layout_search_results_and_caches.tar.gz /path/to/workspace --verify-only
python -B interface/restore_e003_inputs.py held-out /path/to/supplement/e003_held_out_evaluation_inputs.tar.gz /path/to/evaluation-workspace --verify-only --allow-held-out
~~~

For a restore, omit --verify-only, using a separate evaluation copy after
layout selection. The held-out command requires an explicit acknowledgement
and the checksum-verified selected-layout record. Do not use test inputs for
fitting or layout selection.

The role of each notebook is listed in the [layout optimization guide](../joint_layout_optimization/README.md).
The notebooks in the publication tree are for inspection. Their file and
directory names are public names; original code cells and saved outputs are
preserved. The [path correspondence](../provenance/replay_file_index.csv)
identifies the safe original paths for replay. Restoring study data does not
supply absent source files or authorize a new independent test.

For byte-exact E003 source verification, the private source-path registry is
required only for the exact-source route. This is separate from verifying,
restoring and examining the public results. See [reproduction requirements](../provenance/REPRODUCTION_REQUIREMENTS.md).
