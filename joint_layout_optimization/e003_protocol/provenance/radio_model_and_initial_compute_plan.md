# Radio Model Construction and Initial Compute Protocol

Date: 2026-09-07

The companion 21-feature XGBoost model could not be used directly at virtual AP coordinates: its shared fitted booster was unavailable, and the raw AP-specific `LOS_flag` and `LOS_known` inputs cannot be derived from floorplan geometry alone. The relocation-compatible reconstruction uses the remaining 19 features. The shared RSS/RTT model family, fixed seeds, XGBoost configuration, validation early stopping, best-iteration inference and reporting rules are retained. The joint link-availability model is environment-specific.

The initial compute plan specified one four-GH200 allocation and a four-worker queue for 90 planned PPO runs. At the allocation boundary, the plan allowed continuation only from a verified checkpoint with unchanged settings and accumulated compute accounting. The executed optimization subsequently used a CPU fixed-request protocol; consult `e003_outputs/layout_search_records/cpu_fixed_work_v1/fixed_scorer_request_budget.json` in the joint optimization module for the executed configuration.

The initial protocol required resolution of the documented test-data access deviation before execution. The separate resolution record was not located in the reviewed materials. See [test-data access deviation](test_data_access_deviation.md).
