"""Baseline eval launcher (2026-09-02): registers the REASAN-v2 task ids and the BEV-supervised
model type (exactly what eval_bevsup.py registers, so the env/model registry is identical), then
executes the stock scripts/skrl/eval.py in-place with the same argv.

Use together with HISAF_EVAL_POLICY=external|noadapter|apf|vo (and --checkpoint none).
Safe pre-AppLauncher: both imports below are import-light (string entry points / torch only)."""

import os
import runpy

import hisaf.learning.models.temporal_predictive_lstm_vel_token_goalfree  # noqa: F401
import hisaf.reasan_compat.reasan_v8_tasks  # noqa: F401
import hisaf.learning.models.hisaf_model_ray  # noqa: F401  (registers ray_mlp for retrained baselines)
import hisaf.baselines.ray_tasks  # noqa: F401  (registers *RayV8* task ids)
import hisaf.baselines.sync_tasks  # noqa: F401  (registers *OracleV8Sync* / *RayV8Sync* task ids)
import hisaf.baselines.fig_tasks  # noqa: F401  (registers *OracleV8SyncCam* figure task)

_eval = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval.py")
runpy.run_path(_eval, run_name="__main__")
