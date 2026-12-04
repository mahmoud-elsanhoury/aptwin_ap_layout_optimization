# Test-Data Access Deviation

Date: 2026-09-07

During a read-only source inspection, a search included measurement files ending in `_test.csv` and displayed several raw header/sample lines. This was sample-level test-data exposure, not metadata-only access.

The record reports that no values were copied into the experiment inputs, processed, summarized, used for fitting, or used to select or change a method. The model-compatibility decision had already been determined by the unavailable shared booster and the code-level LOS feature definition.

The initial protocol required review of this deviation before further test-data access or execution. A separate resolution record was not located in the reviewed materials. The reported layout selection and data-role checks support the specified within-study evaluation; they do not establish that the dataset was previously unseen or independently replicated.
