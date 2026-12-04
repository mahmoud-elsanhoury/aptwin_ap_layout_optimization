from pathlib import Path

import json
import os
import platform
import time
from math import comb


RUN_DIR = Path(__file__).resolve().parent
NOTEBOOK = RUN_DIR / "E003_RL_ROIHU_SELF_CONTAINED.ipynb"
AMENDMENT_ID = "cpu_fixed_work_v1"

# These values are intentionally supplied by the Slurm launcher so that the
# work budget is visible outside this Python file and cannot be hidden here.
ORACLE_REQUEST_BUDGET = int(os.environ["E003_ORACLE_REQUEST_BUDGET"])
EXACT_LAYOUT_LIMIT = int(os.environ["E003_EXACT_LAYOUT_LIMIT"])

if ORACLE_REQUEST_BUDGET <= 0:
    raise RuntimeError("E003_ORACLE_REQUEST_BUDGET must be positive")
if EXACT_LAYOUT_LIMIT <= 0:
    raise RuntimeError("E003_EXACT_LAYOUT_LIMIT must be positive")

os.chdir(RUN_DIR)

nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
cells = nb["cells"]


def code_cell(marker: str):
    found = []
    for index, cell in enumerate(cells):
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        if marker in source:
            found.append((index, source))
    if len(found) != 1:
        raise RuntimeError(
            f"Expected exactly one code cell for {marker!r}; found {len(found)}"
        )
    return found[0]


# ---------------------------------------------------------------------------
# Load the existing notebook implementation without changing the notebook.
# Only the GH200/CUDA startup gate is bypassed in memory.
# ---------------------------------------------------------------------------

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
    "__name__": "e003_cpu_fixed_work_resume",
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
                raise RuntimeError(f"Notebook startup-gate structure changed: {old}")
            source = source.replace(old, new)

    exec(
        compile(source, f"{NOTEBOOK.name}:cell_{index}", "exec"),
        ns,
        ns,
    )


# ---------------------------------------------------------------------------
# Verify the exact pre-existing campaign identity and completed prerequisites.
# ---------------------------------------------------------------------------
identity_path = ns["OUTPUT_DIR"] / "campaign" / "CAMPAIGN_IDENTITY.json"
if not identity_path.is_file():
    raise RuntimeError("Missing existing CAMPAIGN_IDENTITY.json")

identity = json.loads(identity_path.read_text(encoding="utf-8"))
expected_identity = {
    "schema": "E003_SELF_CONTAINED_NOTEBOOK_CAMPAIGN_V1",
    "notebook_sha256": ns["NOTEBOOK_CODE_SHA256"],
    "data_bundle_sha256": ns["sha256_file"](ns["DATA_BUNDLE"]),
    "contract_sha256": ns["CONTRACT_SHA256"],
    "design_manifest_sha256": ns["DESIGN_MANIFEST_SHA256"],
    "scenarios": list(ns["SCENARIOS"]),
    "modalities": list(ns["MODALITIES"]),
    "seeds": list(ns["SEEDS"]),
    "protected_values_accessed": False,
}
for key, expected_value in expected_identity.items():
    actual_value = identity.get(key)
    if actual_value != expected_value:
        raise RuntimeError(
            f"Campaign identity mismatch for {key}: {actual_value!r} != {expected_value!r}"
        )

for label in ["prepare", "fit"] + [
    f"cache__{scenario}" for scenario in ns["SCENARIOS"]
]:
    if not ns["verify_stage_marker"](label):
        raise RuntimeError(f"Required completed stage missing: {label}")

# Every available stratum must already have passed sanity and completed one-swap.
for scenario in ns["SCENARIOS"]:
    for modality in ns["MODALITIES"]:
        available, _reason = ns["_stratum_status"](ns["OUTPUT_DIR"], scenario, modality)
        if not available:
            continue
        for prefix in ("sanity", "one_swap"):
            label = f"{prefix}__{scenario}__{modality}"
            if not ns["verify_stage_marker"](label):
                raise RuntimeError(f"Latest healthy boundary missing marker: {label}")

if ns["STOP_REQUEST_FILE"].exists():
    raise RuntimeError("allocation_stop.request still exists")

prepared = {
    scenario: ns["_load_prepared"](ns["OUTPUT_DIR"], scenario)
    for scenario in ns["SCENARIOS"]
}


# ---------------------------------------------------------------------------
# Fixed-work amendment identity.
# No result-dependent values are used in these stopping rules.
# ---------------------------------------------------------------------------
# PPO stays algorithmically unchanged except for execution device. Random and
# PPO are both stopped by the same fixed scorer/oracle-request budget. PPO only
# stops after a complete PPO update, so its final log may slightly exceed the
# target; comparisons can use the exact common request prefix.
ns["PPO_PARAMETERS"] = dict(ns["PPO_PARAMETERS"])
ns["PPO_PARAMETERS"]["device"] = "cpu"

amendment_root = ns["OUTPUT_DIR"] / "campaign" / AMENDMENT_ID
amendment_root.mkdir(parents=True, exist_ok=True)
marker_root = amendment_root / "stage_markers"
marker_root.mkdir(parents=True, exist_ok=True)

amendment_config = {
    "schema": "E003_CPU_FIXED_WORK_AMENDMENT_V1",
    "amendment_id": AMENDMENT_ID,
    "source_notebook": NOTEBOOK.name,
    "source_notebook_sha256": ns["NOTEBOOK_CODE_SHA256"],
    "data_bundle_sha256": expected_identity["data_bundle_sha256"],
    "oracle_request_budget_per_seed": ORACLE_REQUEST_BUDGET,
    "random_budget_definition": "one layout-score request per sampled layout, including origin",
    "ppo_budget_definition": "stop after the first complete PPO update whose committed scorer-request count reaches/exceeds the budget",
    "ppo_n_steps_per_update": int(ns["PPO_PARAMETERS"]["n_steps"]),
    "exact_full_enumeration_layout_limit": EXACT_LAYOUT_LIMIT,
    "local_search_stopping_rule": "certified_local_optimum",
    "time_based_scientific_cap": False,
    "ppo_device": "cpu",
    "seeds": list(ns["SEEDS"]),
    "protected_values_accessed": False,
}
config_path = amendment_root / "AMENDMENT_CONFIG.json"
if config_path.is_file():
    existing = json.loads(config_path.read_text(encoding="utf-8"))
    if existing != amendment_config:
        raise RuntimeError(
            "Existing CPU fixed-work amendment config differs. "
            "Do not silently change work budgets mid-campaign."
        )
else:
    ns["atomic_json"](config_path, amendment_config)

config_sha256 = ns["sha256_file"](config_path)
runner_path = Path(__file__).resolve()
runner_sha256 = ns["sha256_file"](runner_path)

job_id = os.environ.get("SLURM_JOB_ID", "manual")
provenance_path = ns["OUTPUT_DIR"] / "submission" / f"CPU_FIXED_WORK_CONTINUATION_{job_id}.json"
ns["atomic_json"](
    provenance_path,
    {
        "status": "CPU_FIXED_WORK_CONTINUATION",
        "amendment_id": AMENDMENT_ID,
        "amendment_config_sha256": config_sha256,
        "runner_sha256": runner_sha256,
        "source_notebook_sha256": ns["NOTEBOOK_CODE_SHA256"],
        "architecture": platform.machine(),
        "torch_version": ns["torch"].__version__,
        "cuda_available": bool(ns["torch"].cuda.is_available()),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_account": os.environ.get("SLURM_JOB_ACCOUNT"),
        "slurm_partition": os.environ.get("SLURM_JOB_PARTITION"),
        "oracle_request_budget_per_seed": ORACLE_REQUEST_BUDGET,
        "exact_full_enumeration_layout_limit": EXACT_LAYOUT_LIMIT,
        "source_notebook_modified": False,
        "protected_values_accessed": False,
    },
)


def artifact_files(path: Path):
    path = Path(path)
    if path.is_file():
        return [path]
    if not path.exists():
        return []
    return sorted(item for item in path.rglob("*") if item.is_file())


def amended_marker_path(label: str) -> Path:
    return marker_root / f"{label}.json"


def verify_amended_marker(label: str) -> bool:
    path = amended_marker_path(label)
    if not path.is_file():
        return False
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("status") != "COMPLETE":
        raise RuntimeError(f"Invalid amended completion marker: {label}")
    if record.get("amendment_config_sha256") != config_sha256:
        raise RuntimeError(f"Amended marker config mismatch: {label}")
    if record.get("runner_sha256") != runner_sha256:
        raise RuntimeError(f"Amended marker runner mismatch: {label}")
    for item in record.get("artifacts", []):
        path = ns["OUTPUT_DIR"] / item["path"]
        if not path.is_file() or ns["sha256_file"](path) != item["sha256"]:
            raise RuntimeError(f"Amended marker artifact mismatch: {label}/{item['path']}")
    return True


def commit_amended_marker(label: str, paths) -> Path:
    files = sorted({p.resolve() for root in paths for p in artifact_files(root)})
    records = []
    for path in files:
        records.append({
            "path": str(path.relative_to(ns["OUTPUT_DIR"].resolve())),
            "sha256": ns["sha256_file"](path),
        })
    marker = amended_marker_path(label)
    ns["atomic_json"](
        marker,
        {
            "status": "COMPLETE",
            "label": label,
            "amendment_id": AMENDMENT_ID,
            "amendment_config_sha256": config_sha256,
            "runner_sha256": runner_sha256,
            "source_notebook_sha256": ns["NOTEBOOK_CODE_SHA256"],
            "artifacts": records,
            "protected_values_accessed": False,
        },
    )
    return marker


def recover_without_time_cap(checkpoint: Path, initial: dict, trace: Path, requests: Path) -> dict:
    state = ns["load_hashed_json"](checkpoint) if checkpoint.is_file() else initial
    ns["_truncate_lines"](trace, int(state.get("committed_trace_lines", 0)))
    ns["_truncate_lines"](requests, int(state.get("committed_request_lines", 0)))
    if state.get("inflight"):
        # Uncommitted work is discarded; only committed work counts.
        state["inflight"] = False
        state["recovered_uncommitted_request"] = True
        ns["write_hashed_json"](checkpoint, state)
    if state.get("status") == "INTERRUPTED":
        state.pop("status", None)
        state.pop("stop_reason", None)
        ns["write_hashed_json"](checkpoint, state)
    return state


def run_random_fixed(scorer, origin, seed: int) -> dict:
    root = scorer.work_root
    trace = root / "trace.jsonl"
    checkpoint = root / "checkpoint_state.json"
    state = recover_without_time_cap(
        checkpoint,
        {
            "method": "random",
            "seed": int(seed),
            "next_index": 0,
            "best_score": None,
            "best_layouts": [],
            "cumulative_active_seconds": 0.0,
            "inflight": False,
            "committed_trace_lines": 0,
            "committed_request_lines": 0,
        },
        trace,
        scorer.request_log,
    )

    stream = ns["UniformLayoutStream"](scorer.c, scorer.m, seed, origin)
    for _ in range(max(0, int(state["next_index"]) - 1)):
        next(stream)

    total = comb(scorer.c, scorer.m)
    target = min(total, ORACLE_REQUEST_BUDGET)
    if int(state["next_index"]) > target:
        raise RuntimeError(
            f"Existing random checkpoint already exceeds fixed-work target: {state['next_index']} > {target}"
        )

    while int(state["next_index"]) < target:
        ns["_stop_at_checkpoint"](checkpoint, state, trace, scorer.request_log)
        layout = origin if int(state["next_index"]) == 0 else next(stream)
        started = ns["_begin"](checkpoint, state, trace, scorer.request_log)
        score = scorer.score(layout)
        ns["_trace"](trace, int(state["next_index"]), layout, score)
        ns["_update_best"](state, layout, score)
        state["next_index"] = int(state["next_index"]) + 1
        ns["_commit"](checkpoint, state, trace, scorer.request_log, started)

    if state.get("best_score") is None:
        raise RuntimeError("Random search retained no valid layout")

    state.update({
        "status": "COMPLETE",
        "budget_mode": AMENDMENT_ID,
        "target_layout_evaluations": int(target),
        "requested_oracle_request_budget": int(ORACLE_REQUEST_BUDGET),
        "evaluated": int(state["next_index"]),
        "domain_exhausted": int(state["next_index"]) == total,
        "stop_reason": "domain_exhausted" if int(state["next_index"]) == total else "fixed_layout_budget",
        "inflight": False,
    })
    ns["write_hashed_json"](checkpoint, state)
    ns["write_hashed_json"](root / "result.json", state)
    return state


def run_local_to_optimum(scorer, origin) -> dict:
    root = scorer.work_root
    trace = root / "trace.jsonl"
    checkpoint = root / "checkpoint_state.json"
    state = recover_without_time_cap(
        checkpoint,
        {
            "method": "local",
            "current_layout": list(origin),
            "current_score": None,
            "neighbour_index": -1,
            "scan_best_score": None,
            "scan_best_layouts": [],
            "next_request": 0,
            "cumulative_active_seconds": 0.0,
            "inflight": False,
            "committed_trace_lines": 0,
            "committed_request_lines": 0,
        },
        trace,
        scorer.request_log,
    )

    if state["current_score"] is None:
        ns["_stop_at_checkpoint"](checkpoint, state, trace, scorer.request_log)
        started = ns["_begin"](checkpoint, state, trace, scorer.request_log)
        score = scorer.score(origin)
        ns["_trace"](trace, 0, origin, score)
        if not score.valid:
            raise RuntimeError("Local-search origin is invalid")
        state.update({
            "current_score": score.value,
            "neighbour_index": 0,
            "scan_best_score": score.value,
            "scan_best_layouts": [list(origin)],
            "next_request": 1,
        })
        ns["_commit"](checkpoint, state, trace, scorer.request_log, started)

    certified = False
    while True:
        ns["_stop_at_checkpoint"](checkpoint, state, trace, scorer.request_log)
        current = tuple(state["current_layout"])
        neighbours = list(ns["one_swap_neighbours"](current, scorer.c))

        if int(state["neighbour_index"]) >= len(neighbours):
            if float(state["scan_best_score"]) < float(state["current_score"]):
                chosen = min(state["scan_best_layouts"])
                state.update({
                    "current_layout": chosen,
                    "current_score": state["scan_best_score"],
                    "neighbour_index": 0,
                    "scan_best_score": state["scan_best_score"],
                    "scan_best_layouts": [chosen],
                })
                ns["write_hashed_json"](checkpoint, state)
                continue
            certified = True
            break

        layout = neighbours[int(state["neighbour_index"])]
        started = ns["_begin"](checkpoint, state, trace, scorer.request_log)
        score = scorer.score(layout)
        ns["_trace"](trace, int(state["next_request"]), layout, score)

        if score.valid and float(score.value) < float(state["scan_best_score"]):
            state["scan_best_score"] = float(score.value)
            state["scan_best_layouts"] = [list(layout)]
        elif score.valid and score.value == state["scan_best_score"] and list(layout) not in state["scan_best_layouts"]:
            state["scan_best_layouts"].append(list(layout))
            state["scan_best_layouts"].sort()

        state["neighbour_index"] = int(state["neighbour_index"]) + 1
        state["next_request"] = int(state["next_request"]) + 1
        ns["_commit"](checkpoint, state, trace, scorer.request_log, started)

    state.update({
        "status": "COMPLETE",
        "budget_mode": AMENDMENT_ID,
        "best_score": state["scan_best_score"],
        "best_layouts": state["scan_best_layouts"],
        "certified": certified,
        "stop_reason": "certified_local_optimum",
        "evaluated": int(state["next_request"]),
        "inflight": False,
    })
    ns["write_hashed_json"](checkpoint, state)
    ns["write_hashed_json"](root / "result.json", state)
    return state


def run_exact_full(scorer) -> dict:
    root = scorer.work_root
    trace = root / "trace.jsonl"
    checkpoint = root / "checkpoint_state.json"
    total = comb(scorer.c, scorer.m)
    if total > EXACT_LAYOUT_LIMIT:
        raise RuntimeError("run_exact_full called for a domain above EXACT_LAYOUT_LIMIT")

    state = recover_without_time_cap(
        checkpoint,
        {
            "method": "exact",
            "next_index": 0,
            "best_score": None,
            "best_layouts": [],
            "cumulative_active_seconds": 0.0,
            "inflight": False,
            "committed_trace_lines": 0,
            "committed_request_lines": 0,
        },
        trace,
        scorer.request_log,
    )

    while int(state["next_index"]) < total:
        ns["_stop_at_checkpoint"](checkpoint, state, trace, scorer.request_log)
        layout = ns["unrank_combination"](int(state["next_index"]), scorer.c, scorer.m)
        started = ns["_begin"](checkpoint, state, trace, scorer.request_log)
        score = scorer.score(layout)
        ns["_trace"](trace, int(state["next_index"]), layout, score)
        ns["_update_best"](state, layout, score)
        state["next_index"] = int(state["next_index"]) + 1
        ns["_commit"](checkpoint, state, trace, scorer.request_log, started)

    if state.get("best_score") is None:
        raise RuntimeError("Exact domain contains no valid layout")

    state.update({
        "status": "COMPLETE",
        "budget_mode": AMENDMENT_ID,
        "certified": True,
        "evaluated": int(state["next_index"]),
        "domain_size": int(total),
        "stop_reason": "domain_exhausted",
        "inflight": False,
    })
    ns["write_hashed_json"](checkpoint, state)
    ns["write_hashed_json"](root / "result.json", state)
    return state


def ppo_request_line_count(path: Path) -> int:
    if not path.is_file():
        return 0
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for _ in handle)


def truncate_ppo_request_log(path: Path, keep: int) -> None:
    if not path.is_file():
        if keep:
            raise RuntimeError("PPO committed request log is missing")
        return
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    if len(lines) < keep:
        raise RuntimeError("PPO request log is shorter than its checkpoint")
    if len(lines) != keep:
        pending = path.with_name(path.name + ".pending")
        pending.write_text("".join(lines[:keep]), encoding="utf-8")
        pending.replace(path)


def cached_layout_count(env) -> int:
    import sqlite3
    with sqlite3.connect(env.scorer.database) as connection:
        return int(
            connection.execute(
                "SELECT COUNT(*) FROM scores WHERE modality=?",
                (env.scorer.modality,),
            ).fetchone()[0]
        )


def train_ppo_fixed_updates(env, seed: int, run_root: Path) -> dict:
    run_root = Path(run_root)
    run_root.mkdir(parents=True, exist_ok=True)
    state_path = run_root / "checkpoint_state.json"

    if state_path.exists():
        state = ns["load_hashed_json"](state_path)
        if state.get("budget_mode") != AMENDMENT_ID:
            raise RuntimeError(
                f"Refusing to mix legacy/time-capped PPO checkpoint with {AMENDMENT_ID}: {run_root}"
            )
        if int(state.get("target_oracle_requests", -1)) != ORACLE_REQUEST_BUDGET:
            raise RuntimeError("PPO oracle-request budget changed mid-identity")
        committed = int(state.get("committed_request_lines", 0))
        truncate_ppo_request_log(env.scorer.request_log, committed)
        if state.get("inflight"):
            state["inflight"] = False
            state["recovered_uncommitted_update"] = True
            ns["write_hashed_json"](state_path, state)
        checkpoint = run_root / state["checkpoint"]
        if not checkpoint.is_file() or ns["sha256_file"](checkpoint) != state["checkpoint_sha256"]:
            raise RuntimeError("PPO resume checkpoint hash mismatch")
        model = ns["MaskablePPO"].load(checkpoint, env=env, device="cpu")
        update = int(state["completed_updates"])
        env.best_layouts = {tuple(layout) for layout in state["best_layouts"]}
        env.best_layout = min(env.best_layouts)
        env.best_value = float(state["best_score"])
        if state.get("status") == "INTERRUPTED":
            state.pop("status", None)
            state.pop("stop_reason", None)
            ns["write_hashed_json"](state_path, state)
    else:
        model = ns["new_model"](env, seed)
        if str(model.policy.device).split(":")[0] != "cpu":
            raise RuntimeError("Maskable PPO policy is not on CPU")
        truncate_ppo_request_log(env.scorer.request_log, 0)
        origin_started = time.monotonic()
        origin = env.scorer.score(env.origin)
        if origin != env.current:
            raise RuntimeError("PPO initial logged origin differs from direct origin score")
        origin_seconds = time.monotonic() - origin_started
        initial = run_root / "ppo_update_000000.zip"
        model.save(initial.with_suffix(""))
        state = {
            "seed": int(seed),
            "budget_mode": AMENDMENT_ID,
            "target_oracle_requests": int(ORACLE_REQUEST_BUDGET),
            "n_steps_per_update": int(ns["PPO_PARAMETERS"]["n_steps"]),
            "completed_updates": 0,
            "checkpoint": initial.name,
            "checkpoint_sha256": ns["sha256_file"](initial),
            "cumulative_active_seconds": origin_seconds,
            "best_layout": list(env.best_layout),
            "best_layouts": [list(layout) for layout in sorted(env.best_layouts)],
            "best_score": env.best_value,
            "domain_exhausted": False,
            "inflight": False,
            "committed_request_lines": ppo_request_line_count(env.scorer.request_log),
        }
        ns["write_hashed_json"](state_path, state)
        update = 0

    while int(state.get("committed_request_lines", 0)) < ORACLE_REQUEST_BUDGET and not state.get("domain_exhausted", False):
        if ns["stop_requested"]():
            state["status"] = "INTERRUPTED"
            state["stop_reason"] = "allocation_checkpoint_boundary"
            state["inflight"] = False
            state["committed_request_lines"] = ppo_request_line_count(env.scorer.request_log)
            ns["write_hashed_json"](state_path, state)
            raise ns["CampaignInterruption"]("PPO stopped at a committed update checkpoint")

        committed_lines = ppo_request_line_count(env.scorer.request_log)
        state["inflight"] = True
        state["inflight_started_utc"] = ns["datetime"].now(ns["timezone"].utc).isoformat()
        state["committed_request_lines"] = committed_lines
        ns["write_hashed_json"](state_path, state)

        started = time.monotonic()
        model.learn(
            total_timesteps=int(ns["PPO_PARAMETERS"]["n_steps"]),
            reset_num_timesteps=False,
            progress_bar=False,
        )
        elapsed = time.monotonic() - started

        update += 1
        temporary = run_root / "checkpoint_pending"
        model.save(temporary)
        temporary_zip = temporary.with_suffix(".zip")
        checkpoint = run_root / f"ppo_update_{update:06d}.zip"
        temporary_zip.replace(checkpoint)

        state = {
            "seed": int(seed),
            "budget_mode": AMENDMENT_ID,
            "target_oracle_requests": int(ORACLE_REQUEST_BUDGET),
            "n_steps_per_update": int(ns["PPO_PARAMETERS"]["n_steps"]),
            "completed_updates": int(update),
            "checkpoint": checkpoint.name,
            "checkpoint_sha256": ns["sha256_file"](checkpoint),
            "cumulative_active_seconds": float(state.get("cumulative_active_seconds", 0.0)) + elapsed,
            "best_layout": list(env.best_layout),
            "best_layouts": [list(layout) for layout in sorted(env.best_layouts)],
            "best_score": env.best_value,
            "domain_exhausted": cached_layout_count(env) >= comb(env.scorer.c, env.scorer.m),
            "inflight": False,
            "committed_request_lines": ppo_request_line_count(env.scorer.request_log),
        }
        ns["write_hashed_json"](state_path, state)

    state["status"] = "COMPLETE"
    state["stop_reason"] = "domain_exhausted" if state.get("domain_exhausted") else "fixed_oracle_request_budget"
    state["target_oracle_requests"] = int(ORACLE_REQUEST_BUDGET)
    state["final_oracle_requests"] = int(state.get("committed_request_lines", 0))
    state["inflight"] = False
    state["committed_request_lines"] = ppo_request_line_count(env.scorer.request_log)
    ns["write_hashed_json"](state_path, state)
    ns["atomic_json"](run_root / "run_status.json", state)
    return state


def write_unavailable_marker(label: str, phase_path: Path, reason: str):
    ns["atomic_json"](
        phase_path / "UNAVAILABLE.json",
        {"status": "UNAVAILABLE", "reason": reason, "amendment_id": AMENDMENT_ID},
    )
    commit_amended_marker(label, [phase_path])


print("[OK] Existing E003 campaign identity verified.", flush=True)
print("[OK] Healthy boundary verified through sanity + one-swap for every available stratum.", flush=True)
print(f"[CHECK] CPU architecture={platform.machine()}; CUDA={ns['torch'].cuda.is_available()}", flush=True)
print(
    f"[FIXED WORK] random/PPO oracle-request budget={ORACLE_REQUEST_BUDGET}/seed; "
    f"PPO update size={int(ns['PPO_PARAMETERS']['n_steps'])} timesteps; "
    f"exact full enumeration only when domain<={EXACT_LAYOUT_LIMIT}; local=to certified optimum",
    flush=True,
)
print("[FIXED WORK] no scientific wall-clock/active-compute cap is used.", flush=True)

try:
    # -----------------------------------------------------------------------
    # 1) RANDOM: fixed number of layout evaluations per seed.
    # -----------------------------------------------------------------------
    for scenario in ns["SCENARIOS"]:
        for modality in ns["MODALITIES"]:
            available, reason = ns["_stratum_status"](ns["OUTPUT_DIR"], scenario, modality)
            for seed in ns["SEEDS"]:
                label = f"random__{scenario}__{modality}__seed_{seed}"
                phase = f"random_seed_{seed}"
                work_root = ns["OUTPUT_DIR"] / "results" / scenario / modality / phase
                if not available:
                    if not verify_amended_marker(label):
                        write_unavailable_marker(label, work_root, reason)
                    continue
                if verify_amended_marker(label):
                    continue
                print(f"[RUN] fixed-work random {scenario}/{modality}/seed={seed}", flush=True)
                scorer = ns["_scorer"](ns["OUTPUT_DIR"], scenario, modality, phase)
                result = run_random_fixed(scorer, prepared[scenario].origin_layout, int(seed))
                commit_amended_marker(label, [scorer.work_root])
                print(
                    f"[OK] random {scenario}/{modality}/seed={seed}: "
                    f"evaluated={result['evaluated']} stop={result['stop_reason']}",
                    flush=True,
                )

    # -----------------------------------------------------------------------
    # 2) LOCAL: deterministic steepest improvement to certified local optimum.
    # -----------------------------------------------------------------------
    for scenario in ns["SCENARIOS"]:
        for modality in ns["MODALITIES"]:
            label = f"local__{scenario}__{modality}"
            phase = "local"
            work_root = ns["OUTPUT_DIR"] / "results" / scenario / modality / phase
            available, reason = ns["_stratum_status"](ns["OUTPUT_DIR"], scenario, modality)
            if not available:
                if not verify_amended_marker(label):
                    write_unavailable_marker(label, work_root, reason)
                continue
            if verify_amended_marker(label):
                continue
            print(f"[RUN] local-to-optimum {scenario}/{modality}", flush=True)
            scorer = ns["_scorer"](ns["OUTPUT_DIR"], scenario, modality, phase)
            result = run_local_to_optimum(scorer, prepared[scenario].origin_layout)
            commit_amended_marker(label, [scorer.work_root])
            print(
                f"[OK] local {scenario}/{modality}: evaluated={result['evaluated']} certified={result['certified']}",
                flush=True,
            )

    # -----------------------------------------------------------------------
    # 3) EXACT: full enumeration only for hardware-independent small domains.
    # -----------------------------------------------------------------------
    for scenario in ns["SCENARIOS"]:
        for modality in ns["MODALITIES"]:
            label = f"exact__{scenario}__{modality}"
            phase = "exact"
            work_root = ns["OUTPUT_DIR"] / "results" / scenario / modality / phase
            available, reason = ns["_stratum_status"](ns["OUTPUT_DIR"], scenario, modality)
            if not available:
                if not verify_amended_marker(label):
                    write_unavailable_marker(label, work_root, reason)
                continue
            if verify_amended_marker(label):
                continue

            scorer = ns["_scorer"](ns["OUTPUT_DIR"], scenario, modality, phase)
            domain_size = comb(scorer.c, scorer.m)
            tractability = {
                "schema": "E003_FIXED_WORK_EXACT_TRACTABILITY_V1",
                "classification": "EXACT_ATTEMPT" if domain_size <= EXACT_LAYOUT_LIMIT else "NOT_TRACTABLE_FIXED_WORK",
                "domain_size": int(domain_size),
                "exact_layout_limit": int(EXACT_LAYOUT_LIMIT),
                "hardware_independent": True,
                "amendment_id": AMENDMENT_ID,
                "protected_values_accessed": False,
            }
            ns["atomic_json"](scorer.work_root / "tractability_fixed_work.json", tractability)
            if domain_size <= EXACT_LAYOUT_LIMIT:
                print(f"[RUN] exact-full {scenario}/{modality}: domain={domain_size}", flush=True)
                result = run_exact_full(scorer)
                print(
                    f"[OK] exact {scenario}/{modality}: evaluated={result['evaluated']} certified=True",
                    flush=True,
                )
            else:
                print(
                    f"[SKIP] exact {scenario}/{modality}: domain={domain_size} > fixed limit={EXACT_LAYOUT_LIMIT}",
                    flush=True,
                )
            commit_amended_marker(label, [scorer.work_root])

    # -----------------------------------------------------------------------
    # 4) PPO: same Maskable-PPO configuration, CPU device, fixed update count.
    # -----------------------------------------------------------------------
    for scenario in ns["SCENARIOS"]:
        for modality in ns["MODALITIES"]:
            available, reason = ns["_stratum_status"](ns["OUTPUT_DIR"], scenario, modality)
            for seed in ns["SEEDS"]:
                label = f"ppo__{scenario}__{modality}__seed_{seed}"
                phase = f"ppo_seed_{seed}"
                work_root = ns["OUTPUT_DIR"] / "results" / scenario / modality / phase
                if not available:
                    if not verify_amended_marker(label):
                        write_unavailable_marker(label, work_root, reason)
                    continue
                if verify_amended_marker(label):
                    continue
                print(f"[RUN] CPU PPO {scenario}/{modality}/seed={seed}", flush=True)
                scorer = ns["_scorer"](ns["OUTPUT_DIR"], scenario, modality, phase)
                env = ns["APLayoutEnv"](scorer, prepared[scenario].origin_layout)
                result = train_ppo_fixed_updates(env, int(seed), work_root)
                commit_amended_marker(label, [work_root])
                print(
                    f"[OK] PPO {scenario}/{modality}/seed={seed}: "
                    f"updates={result['completed_updates']} requests={result['final_oracle_requests']} stop={result['stop_reason']}",
                    flush=True,
                )

except ns["CampaignInterruption"] as exc:
    partial = amendment_root / "PARTIAL_STATUS.json"
    ns["atomic_json"](
        partial,
        {
            "status": "INTERRUPTED_AT_COMMITTED_CHECKPOINT",
            "reason": str(exc),
            "amendment_id": AMENDMENT_ID,
            "amendment_config_sha256": config_sha256,
            "runner_sha256": runner_sha256,
            "protected_values_accessed": False,
        },
    )
    print(f"[OK] Fixed-work CPU continuation checkpointed safely: {exc}", flush=True)
else:
    complete_path = amendment_root / "COMPLETE.json"
    ns["atomic_json"](
        complete_path,
        {
            "status": "COMPLETE",
            "amendment_id": AMENDMENT_ID,
            "amendment_config_sha256": config_sha256,
            "runner_sha256": runner_sha256,
            "oracle_request_budget_per_seed": ORACLE_REQUEST_BUDGET,
            "exact_full_enumeration_layout_limit": EXACT_LAYOUT_LIMIT,
            "protected_values_accessed": False,
        },
    )
    print("[OK] CPU fixed-work optimization campaign finished.", flush=True)
    print(f"[SAVED] {complete_path.relative_to(RUN_DIR)}", flush=True)
