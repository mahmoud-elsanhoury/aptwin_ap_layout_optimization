
from pathlib import Path

import json

import os

import platform



RUN_DIR = Path(__file__).resolve().parent

NOTEBOOK = RUN_DIR / "E003_RL_ROIHU_SELF_CONTAINED.ipynb"



os.chdir(RUN_DIR)



nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))

cells = nb["cells"]





def code_cell(marker):

    found = []



    for index, cell in enumerate(cells):

        if cell.get("cell_type") != "code":

            continue



        source = "".join(cell.get("source", []))



        if marker in source:

            found.append((index, source))



    if len(found) != 1:

        raise RuntimeError(

            f"Expected exactly one code cell for {marker!r}; "

            f"found {len(found)}"

        )



    return found[0]





# ------------------------------------------------------------

# Load the original embedded E003 implementation.

#

# We bypass ONLY the notebook's GH200/CUDA startup requirement

# in memory. The source notebook itself is never modified.

# ------------------------------------------------------------



definition_markers = [

    "Imports, environment, and persistent paths",

    "Frozen experiment configuration",

    "Integrity, records, and development access guard",

    "Relocation-compatible features and development data",

    "Shared surrogate fitting and prediction cache",

    "Layouts, positioning, and common scorer",

    "Search baselines, RL environment, and PPO training",

    "Runner helpers, diagnostics, freeze, and stage markers",

]



ns = {

    "__name__": "e003_cpu_baseline_resume",

    "E003_CPU_BASELINE_MODE": True,

}



for marker in definition_markers:

    index, source = code_cell(marker)



    if marker == "Imports, environment, and persistent paths":

        replacements = {

            'if architecture not in {"aarch64", "arm64"}:':

                'if (not globals().get("E003_CPU_BASELINE_MODE", False)) and architecture not in {"aarch64", "arm64"}:',



            'if not WORKER_MODE and (not cuda_available or cuda_count < 4):':

                'if (not globals().get("E003_CPU_BASELINE_MODE", False)) and not WORKER_MODE and (not cuda_available or cuda_count < 4):',



            'if WORKER_MODE and (not cuda_available or cuda_count != 1):':

                'if (not globals().get("E003_CPU_BASELINE_MODE", False)) and WORKER_MODE and (not cuda_available or cuda_count != 1):',

        }



        for old, new in replacements.items():

            if source.count(old) != 1:

                raise RuntimeError(

                    f"Notebook startup-gate structure changed: {old}"

                )



            source = source.replace(old, new)



    exec(

        compile(

            source,

            f"{NOTEBOOK.name}:cell_{index}",

            "exec",

        ),

        ns,

        ns,

    )





# ------------------------------------------------------------

# Verify exact existing campaign identity.

# ------------------------------------------------------------



identity_path = (

    ns["OUTPUT_DIR"]

    / "campaign"

    / "CAMPAIGN_IDENTITY.json"

)



if not identity_path.is_file():

    raise RuntimeError(

        "Missing existing CAMPAIGN_IDENTITY.json"

    )



identity = json.loads(

    identity_path.read_text(encoding="utf-8")

)



expected_identity = {

    "schema": "E003_SELF_CONTAINED_NOTEBOOK_CAMPAIGN_V1",

    "notebook_sha256": ns["NOTEBOOK_CODE_SHA256"],

    "data_bundle_sha256": ns["sha256_file"](

        ns["DATA_BUNDLE"]

    ),

    "contract_sha256": ns["CONTRACT_SHA256"],

    "design_manifest_sha256":

        ns["DESIGN_MANIFEST_SHA256"],

    "scenarios": list(ns["SCENARIOS"]),

    "modalities": list(ns["MODALITIES"]),

    "seeds": list(ns["SEEDS"]),

    "protected_values_accessed": False,

}



for key, expected_value in expected_identity.items():

    actual_value = identity.get(key)



    if actual_value != expected_value:

        raise RuntimeError(

            f"Campaign identity mismatch for {key}: "

            f"{actual_value!r} != {expected_value!r}"

        )





# ------------------------------------------------------------

# Verify prerequisite completed work.

# ------------------------------------------------------------



required_markers = [

    "prepare",

    "fit",

]



required_markers += [

    f"cache__{scenario}"

    for scenario in ns["SCENARIOS"]

]



for label in required_markers:

    if not ns["verify_stage_marker"](label):

        raise RuntimeError(

            f"Required completed stage missing: {label}"

        )





# ------------------------------------------------------------

# A stale stop request must NOT be present.

# Launcher removes it deliberately before this starts.

# ------------------------------------------------------------



if ns["STOP_REQUEST_FILE"].exists():

    raise RuntimeError(

        "allocation_stop.request still exists"

    )





# ------------------------------------------------------------

# Reload already prepared development state.

# No refitting, no cache rebuilding.

# ------------------------------------------------------------



ns["prepared"] = {

    scenario: ns["_load_prepared"](

        ns["OUTPUT_DIR"],

        scenario,

    )

    for scenario in ns["SCENARIOS"]

}





# ------------------------------------------------------------

# Record this CPU-only continuation separately.

# ------------------------------------------------------------



job_id = os.environ.get(

    "SLURM_JOB_ID",

    "manual",

)



provenance_path = (

    ns["OUTPUT_DIR"]

    / "submission"

    / f"CPU_BASELINE_CONTINUATION_{job_id}.json"

)



ns["atomic_json"](

    provenance_path,

    {

        "status": "CPU_BASELINE_CONTINUATION",

        "source_notebook": NOTEBOOK.name,

        "source_notebook_sha256":

            ns["NOTEBOOK_CODE_SHA256"],

        "architecture": platform.machine(),

        "torch_version": ns["torch"].__version__,

        "cuda_available":

            bool(ns["torch"].cuda.is_available()),

        "slurm_job_id":

            os.environ.get("SLURM_JOB_ID"),

        "slurm_account":

            os.environ.get("SLURM_JOB_ACCOUNT"),

        "slurm_partition":

            os.environ.get("SLURM_JOB_PARTITION"),

        "stages": [

            "one_swap",

            "random",

            "local",

            "exact",

        ],

        "ppo_executed": False,

        "source_notebook_modified": False,

        "protected_values_accessed": False,

    },

)



print(

    "[OK] Existing E003 campaign identity verified.",

    flush=True,

)



print(

    f"[CHECK] CPU architecture={platform.machine()}; "

    f"CUDA={ns['torch'].cuda.is_available()}",

    flush=True,

)



print(

    "[RESUME] one-swap verification/resume -> "

    "random -> local -> exact",

    flush=True,

)



print(

    "[RESUME] PPO will NOT run in this allocation.",

    flush=True,

)





# ------------------------------------------------------------

# Execute ORIGINAL notebook scientific cells verbatim.

#

# Section 12: one-swap

# Section 13: random

# Section 14: local

# Section 15: exact

# ------------------------------------------------------------



continuation_markers = [

    "Exhaustive one-swap reference",

    "Uniform random-search baseline",

    "Deterministic steepest-improvement local search",

    "Conditional exhaustive joint search",

]



for marker in continuation_markers:



    if ns.get("CAMPAIGN_PARTIAL", False):

        break



    index, source = code_cell(marker)



    print(

        f"[RUN] {marker}",

        flush=True,

    )



    exec(

        compile(

            source,

            f"{NOTEBOOK.name}:cell_{index}",

            "exec",

        ),

        ns,

        ns,

    )





if ns.get("CAMPAIGN_PARTIAL", False):

    print(

        "[OK] CPU continuation stopped at a "

        "committed checkpoint.",

        flush=True,

    )



else:

    print(

        "[OK] CPU baseline continuation finished.",

        flush=True,

    )



    print(

        "[NEXT] Remaining E003 work is PPO on GPU.",

        flush=True,

    )

