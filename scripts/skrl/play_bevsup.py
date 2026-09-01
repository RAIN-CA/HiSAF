"""Play launcher for the BEV-supervised goal-free model.

Registers the goal-free model type into the HiSAF registry (pulls only
torch/skrl, no omni/kit, so it is safe before AppLauncher), then executes the
stock scripts/skrl/play.py in-place with the same argv. Existing files stay
untouched.
"""

import os
import runpy

import hisaf.learning.models.temporal_predictive_lstm_vel_token_goalfree  # noqa: F401

_play = os.path.join(os.path.dirname(os.path.abspath(__file__)), "play.py")
runpy.run_path(_play, run_name="__main__")
