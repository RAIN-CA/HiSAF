"""Training launcher for the retrained baselines (2026-09-03): registers the ray-observation tasks and the
ray MLP model type, then executes the stock scripts/skrl/train_bevsup.py in-place with the same argv
(train_bevsup.py itself is untouched). Use with HISAF_MODEL_TYPE=ray_mlp and HISAF_BEV_SUP=0.
Safe pre-AppLauncher: the model module pulls only torch/skrl, the task module only gymnasium."""

import os
import runpy

import hisaf.learning.models.hisaf_model_ray  # noqa: F401  (registers ray_mlp / c2_ray / reasan_arch)
import hisaf.baselines.ray_tasks  # noqa: F401  (registers *RayV8* task ids)

_train = os.path.join(os.path.dirname(os.path.abspath(__file__)), "train_bevsup.py")
runpy.run_path(_train, run_name="__main__")
