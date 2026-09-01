"""HiSAF V8 model: V6.1 advection rollout, unchanged maths, on the LiDAR float BEV.

Same parameter tree as V6.1 (checkpoints are cross-loadable ONLY if
HISAF_V61_FLOW_GRID matches; V8 scripts use 16 vs V6.1's 8, so V8 and V6.1
checkpoints are NOT interchangeable in practice). Separate class for
provenance in logs / registry and for the reactive ablation key.

Geometry contract with the V8 tasks (both sides read env vars, the check
script cross-validates them against the task cfg):
    HISAF_MODEL_GRID_SIZE=32
    HISAF_BEV_XMIN=-4.0 HISAF_BEV_XMAX=4.0 HISAF_BEV_YMIN=-4.0 HISAF_BEV_YMAX=4.0
    HISAF_V61_FLOW_GRID=16      0.5 m flow cells (same physical granularity as V6.1)
    HISAF_V61_MAX_DISP=2.5      targets live in the CURRENT robot frame, so only
                                obstacle displacement matters: <= 2.0 m/s * 1.0 s
"""

from __future__ import annotations

import os

from .hisaf_model_v61 import HiSAFModelV61


class HiSAFModelV8(HiSAFModelV61):
    """V8 flagship: identical computation to V6.1."""

    def __init__(self, observation_space, action_space, device):
        super().__init__(observation_space, action_space, device)
        print(
            "[HiSAF][V8] lidar float-BEV generation:",
            f"grid={self.grid_size}x{self.grid_size}",
            f"window=[{self._v6_xmin},{self._v6_xmax}]x[{self._v6_ymin},{self._v6_ymax}]",
            f"flow_grid={self.v61_flow_grid}",
            f"max_disp={self._v61_max_disp}",
            f"risk_radius={self._v6_risk_radius}",
            f"has_rollout={self.HAS_ROLLOUT}",
        )
        self._v8_geometry_warnings()

    def _v8_geometry_warnings(self):
        span_x = float(self._v6_xmax) - float(self._v6_xmin)
        span_y = float(self._v6_ymax) - float(self._v6_ymin)
        if abs(span_x - 8.0) > 1e-6 or abs(span_y - 8.0) > 1e-6:
            print(
                "[HiSAF][V8][WARN] model window is not the V8 +-4 m window: "
                f"HISAF_BEV_XMIN/XMAX/YMIN/YMAX give spans ({span_x:.2f}, {span_y:.2f}) m."
            )
        flow_cell = max(span_x, span_y) / max(int(self.v61_flow_grid), 1)
        obstacle_diameter = float(os.environ.get("HISAF_V8_OBSTACLE_DIAMETER", "0.70"))
        if flow_cell > obstacle_diameter:
            print(
                "[HiSAF][V8][WARN] flow cell "
                + f"{flow_cell:.3f} m is wider than the obstacle ({obstacle_diameter:.2f} m); "
                + "raise HISAF_V61_FLOW_GRID (V8 default 16)."
            )
        interval_s = float(self.rollout_frame_interval_steps) * 0.02
        horizon_s = interval_s * float(self.future_steps)
        v_obs = float(os.environ.get("HISAF_V8_MAX_OBSTACLE_SPEED", "2.0"))
        need = v_obs * horizon_s
        if float(self._v61_max_disp) < need:
            print(
                "[HiSAF][V8][WARN] max_disp "
                + f"{self._v61_max_disp:.2f} m < {need:.2f} m = {v_obs:.1f} m/s obstacle over "
                + f"the {horizon_s:.1f} s horizon; raise HISAF_V61_MAX_DISP."
            )


class HiSAFModelV8NoRoll(HiSAFModelV8):
    """Reactive ablation: no rollout tokens, zero risk vector; heads kept as dead params."""

    HAS_ROLLOUT = False


# --- self-registration (registry.py untouched) ---
from . import registry as _hisaf_registry  # noqa: E402

for _k, _cls in (
    ("hisaf_v8", HiSAFModelV8),
    ("v8", HiSAFModelV8),
    ("v8_full", HiSAFModelV8),
    ("v8_noroll", HiSAFModelV8NoRoll),
):
    _hisaf_registry._MODEL_REGISTRY[_k] = _cls
