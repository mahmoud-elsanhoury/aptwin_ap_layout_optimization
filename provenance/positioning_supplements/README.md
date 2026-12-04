# Positioning and relocation supplements

The 13 CP ZIPs contain saved scientific results and replay data. Their public
package names and checksums are listed in cp_package_index.csv.
cp_file_index.csv contains the individual file hashes. The six superseded
protocol and run records are not needed to replay the results.

From the release root (replace the example paths):

~~~sh
python -B interface/restore_positioning_results.py --archives /path/to/supplement --all --verify-only --allow-saved-results
python -B interface/restore_positioning_results.py --archives /path/to/supplement --checkpoint cp1 --destination /path/to/new-results --allow-saved-results
~~~

The explicit acknowledgement is required because the archives include
held-out evidence. They are not a source for training, tuning, or new blind
tests. Restoring only copies the verified files into a new workspace.

These transport checks do not replace the original experiment hashes.
Use the [reproduction guide](../REPRODUCTION_REQUIREMENTS.md) to distinguish
compatibility with the public results from source-level exact replay.
