# Reproduction Requirements and Data Availability

The repository includes experimental results, trained radio models, numerical implementations, evaluation notebooks and software requirements. Compute-site settings are configurable.

For exact reproduction of the experiments, the source files and input bundles used for the reported runs must be available with their recorded checksums. Supplementary research materials are deposited on [Zenodo](https://doi.org/10.5281/zenodo.24823184). Contact the repository maintainer regarding access to the exact source snapshots and checksum-pinned inputs. The [supplementary material index](positioning_supplements/README.md) identifies the additional positioning and relocation results; the [interface guide](../interface/README.md) describes the joint optimization inputs.

## Verify the distributed files

From the repository root on Linux:

```sh
sha256sum -c SHA256SUMS.txt
```

On macOS:

```sh
shasum -a 256 -c SHA256SUMS.txt
```

Use the repository and supplement checksum files to verify the downloaded files.
The [E003 file index](replay_file_index.csv) maps repository paths to the paths
expected for exact replay. Data roles are unchanged.

The saved CP8 evaluation can be reproduced without the original workstation metadata:

~~~sh
python -B tools/replay_cp8_saved_evaluation.py /path/to/cp8_virtual_relocation_held_out_evaluation.zip /path/to/new-results --allow-saved-held-out
~~~

This runs only the unchanged aggregation on the saved estimates and verifies
all five tables on the original comparison population.

Exact E003 source verification, when required by the original notebook or
experiment, uses a preserved private path registry whose checksum is recorded
in the public index. The digest check is limited to that exact-source route;
the public archive verifiers and saved-results checks do not require private
copies. The full original E003 data bundle is not the public training and
validation ZIP. No scientific checksum or test-access check has been relaxed.

## Reproduce the reported evaluations

Use an independent working directory and the required source snapshot and input bundles. Verify their checksums before execution. The positioning, AP removal, availability, and relocation scripts also require exact source identities in their configurations and protocol manifests. The held-out joint evaluation notebook requires the exact executed development notebook. These checks must remain unchanged. In particular, the AP removal experiments require the recorded numerical environment; changing solver tolerances to obtain agreement is not appropriate.

The [AP removal report](AP_REMOVAL_REPRODUCTION_REPORT.md) and [joint optimization report](E003_REPRODUCTION_REPORT.md) document numerical agreement and the tested environments. These checks cover saved-result aggregation, positioning calculations and inference using trained models, rather than a complete independent model-training and optimization campaign.

The experiments use model-predicted radio measurements at virtual AP coordinates. Their results do not establish physical performance after moving APs.

## Evaluation protocol

The companion cross-family radio-model table reports variants selected using test metrics and is descriptive. It is not an independent evaluation of validation-selected variants. The comparison of the 21-feature companion model and the 19-feature relocation-compatible model is diagnostic; valid-link conditioning and fitting populations also differ.

The joint search used a fixed number of logged scorer requests, including repeated and cached layouts, rather than equal compute time. The held-out results report development-selected representatives; all-seed held-out positioning and the four-state held-out availability loss specified in the initial protocol were not located in the reviewed materials.

Official test data were reused across analyses. A [test-data access deviation](../joint_layout_optimization/e003_protocol/provenance/test_data_access_deviation.md) records exposure to a few sample lines before optimization, reported non-use and the absence of a separately located resolution record. The within-study evaluation is not a new independent blinded replication.

## Windows checkouts

Git attributes keep distributed bytes unchanged even when Windows Git has
line-ending conversion enabled. For an older checkout use a fresh clone with
core.autocrlf=false. Do not regenerate the checksums to hide byte changes.
