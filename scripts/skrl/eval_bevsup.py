"""Eval launcher that registers the BEV-supervised goal-free model type,
then executes the stock scripts/skrl/eval.py in-place with the same argv.
Safe pre-AppLauncher (pulls only torch/skrl). Existing files untouched."""

import os
import runpy

import hisaf.learning.models.temporal_predictive_lstm_vel_token_goalfree  # noqa: F401

_eval = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval.py")
runpy.run_path(_eval, run_name="__main__")
