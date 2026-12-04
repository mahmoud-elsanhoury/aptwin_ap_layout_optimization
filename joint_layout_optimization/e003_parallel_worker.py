#!/usr/bin/env python3
from pathlib import Path
import json
import os
import sys
from math import comb

RUN_DIR = Path(__file__).resolve().parent
BASE_RUNNER = RUN_DIR / "resume_e003_cpu_fixedwork.py"
SENTINEL = 'print("[OK] Existing E003 campaign identity verified.", flush=True)'

# Load the exact fixed-work implementation, but stop before its serial orchestration loop.
source = BASE_RUNNER.read_text(encoding="utf-8")
if source.count(SENTINEL) != 1:
    raise RuntimeError("Fixed-work runner structure changed; refusing to guess where orchestration starts")
prefix = source.split(SENTINEL, 1)[0]

# Make the imported implementation see the authoritative runner as __file__,
# preserving its existing runner SHA in amended stage markers.
g = {
    "__file__": str(BASE_RUNNER),
    "__name__": "e003_parallel_worker_loader",
}
exec(compile(prefix, str(BASE_RUNNER), "exec"), g, g)

ns = g["ns"]

# Replace the serial allocation stop flag with this array element's private stop flag.
stop_file = Path(os.environ["E003_ARRAY_STOP_FILE"]).resolve()
stop_file.parent.mkdir(parents=True, exist_ok=True)
ns["STOP_REQUEST_FILE"] = stop_file
os.environ["E003_STOP_REQUEST_FILE"] = str(stop_file)

# Build a deterministic one-task-per-identity array.
tasks = []
for scenario in ns["SCENARIOS"]:
    for modality in ns["MODALITIES"]:
        for seed in ns["SEEDS"]:
            tasks.append(("random", scenario, modality, int(seed)))
for scenario in ns["SCENARIOS"]:
    for modality in ns["MODALITIES"]:
        tasks.append(("local", scenario, modality, None))
for scenario in ns["SCENARIOS"]:
    for modality in ns["MODALITIES"]:
        tasks.append(("exact", scenario, modality, None))
for scenario in ns["SCENARIOS"]:
    for modality in ns["MODALITIES"]:
        for seed in ns["SEEDS"]:
            tasks.append(("ppo", scenario, modality, int(seed)))

task_id = int(os.environ["SLURM_ARRAY_TASK_ID"])
if not (0 <= task_id < len(tasks)):
    raise RuntimeError(f"Array task id {task_id} outside 0..{len(tasks)-1}")

method, scenario, modality, seed = tasks[task_id]
available, reason = ns["_stratum_status"](ns["OUTPUT_DIR"], scenario, modality)

if method in ("random", "ppo"):
    label = f"{method}__{scenario}__{modality}__seed_{seed}"
    phase = f"{method}_seed_{seed}"
else:
    label = f"{method}__{scenario}__{modality}"
    phase = method

work_root = ns["OUTPUT_DIR"] / "results" / scenario / modality / phase
print(f"[TASK] id={task_id}/{len(tasks)-1} {method} {scenario}/{modality}" + (f"/seed={seed}" if seed is not None else ""), flush=True)

# Completed work is immutable and is only verified/skipped.
if g["verify_amended_marker"](label):
    print(f"[SKIP] already complete: {label}", flush=True)
    raise SystemExit(0)

if not available:
    g["write_unavailable_marker"](label, work_root, reason)
    print(f"[SKIP] unavailable stratum: {scenario}/{modality}: {reason}", flush=True)
    raise SystemExit(0)

try:
    if method == "random":
        scorer = ns["_scorer"](ns["OUTPUT_DIR"], scenario, modality, phase)
        result = g["run_random_fixed"](scorer, g["prepared"][scenario].origin_layout, seed)
        g["commit_amended_marker"](label, [scorer.work_root])
        print(f"[OK] {label}: evaluated={result['evaluated']} stop={result['stop_reason']}", flush=True)

    elif method == "local":
        scorer = ns["_scorer"](ns["OUTPUT_DIR"], scenario, modality, phase)
        result = g["run_local_to_optimum"](scorer, g["prepared"][scenario].origin_layout)
        g["commit_amended_marker"](label, [scorer.work_root])
        print(f"[OK] {label}: evaluated={result['evaluated']} certified={result['certified']}", flush=True)

    elif method == "exact":
        scorer = ns["_scorer"](ns["OUTPUT_DIR"], scenario, modality, phase)
        domain_size = comb(scorer.c, scorer.m)
        tractability = {
            "schema": "E003_FIXED_WORK_EXACT_TRACTABILITY_V1",
            "classification": "EXACT_ATTEMPT" if domain_size <= g["EXACT_LAYOUT_LIMIT"] else "NOT_TRACTABLE_FIXED_WORK",
            "domain_size": int(domain_size),
            "exact_layout_limit": int(g["EXACT_LAYOUT_LIMIT"]),
            "hardware_independent": True,
            "amendment_id": g["AMENDMENT_ID"],
            "protected_values_accessed": False,
        }
        ns["atomic_json"](scorer.work_root / "tractability_fixed_work.json", tractability)
        if domain_size <= g["EXACT_LAYOUT_LIMIT"]:
            result = g["run_exact_full"](scorer)
            print(f"[OK] {label}: evaluated={result['evaluated']} certified=True", flush=True)
        else:
            print(f"[SKIP] {label}: domain={domain_size} > limit={g['EXACT_LAYOUT_LIMIT']}", flush=True)
        g["commit_amended_marker"](label, [scorer.work_root])

    elif method == "ppo":
        scorer = ns["_scorer"](ns["OUTPUT_DIR"], scenario, modality, phase)
        env = ns["APLayoutEnv"](scorer, g["prepared"][scenario].origin_layout)
        result = g["train_ppo_fixed_updates"](env, seed, work_root)
        g["commit_amended_marker"](label, [work_root])
        print(f"[OK] {label}: updates={result['completed_updates']} requests={result['final_oracle_requests']} stop={result['stop_reason']}", flush=True)

    else:
        raise RuntimeError(f"Unknown method: {method}")

except ns["CampaignInterruption"] as exc:
    print(f"[CHECKPOINTED] {label}: {exc}", flush=True)
    # Deliberately non-zero so an interrupted task cannot be mistaken for complete.
    raise SystemExit(99)
