"""HiSAF V7: advection rollout on a ray-cast BEV.

The decoder maths is V6.1's unchanged (cumulative flow field + visibility gate,
pred_k = sigmoid(alpha_k) * grid_sample(C, id - d_k)). What changes at V7 is the
world the decoder looks at:

  * the BEV is produced by the MultiMeshRayCaster (binary occupancy from 2304
    downward rays) instead of an analytic gaussian rasterisation of ground-truth
    obstacle centres, so the perception front end is reproducible on hardware;
  * the window grows from 4 m x 4 m / 32x32 to 7 m x 7 m / 48x48, robot-centred.

Two geometry-driven parameter changes follow from the wider window and are set
by the V7 training scripts rather than hard-coded here:

  HISAF_V61_FLOW_GRID  8 -> 16   an 8x8 flow field over +-3.5 m is 0.875 m per
                                 cell, wider than the whole 0.7 m obstacle, so
                                 the field cannot resolve a single obstacle's
                                 motion. 16x16 gives 0.4375 m per cell.
  HISAF_V61_MAX_DISP  2.5 -> 4.5 head-on relative displacement over the K=5
                                 (1.0 s) horizon reaches ~3.45 m, which the old
                                 tanh cap could not represent.

This module deliberately does not touch hisaf_model_v61.py beyond adding the
registration hook: V6.1 checkpoints must stay loadable so the cross-generation
table can still be evaluated.
"""

import os

from .hisaf_model_v61 import HiSAFModelV61


class HiSAFModelV7(HiSAFModelV61):
    """V7 flagship. Same computation as V6.1; separate class for provenance."""

    def __init__(self, observation_space, action_space, device):
        super().__init__(observation_space, action_space, device)
        print(
            "[HiSAF][V7] ray-cast BEV generation:",
            f"grid={self.grid_size}x{self.grid_size}",
            f"window=[{self._v6_xmin},{self._v6_xmax}]x[{self._v6_ymin},{self._v6_ymax}]",
            f"flow_grid={self.v61_flow_grid}",
            f"max_disp={self._v61_max_disp}",
            f"has_rollout={self.HAS_ROLLOUT}",
        )
        self._v7_geometry_warnings()

    def _v7_geometry_warnings(self):
        """Loud, non-fatal checks for the two parameters that silently degrade.

        Both failure modes are invisible in the loss curve: an oversized flow
        cell simply cannot express single-obstacle motion, and a displacement
        cap below the true horizon displacement clips the target out of reach.
        """
        span_x = float(self._v6_xmax) - float(self._v6_xmin)
        span_y = float(self._v6_ymax) - float(self._v6_ymin)
        flow_cell = max(span_x, span_y) / max(int(self.v61_flow_grid), 1)
        obstacle_diameter = float(os.environ.get("HISAF_V7_OBSTACLE_DIAMETER", "0.70"))
        if flow_cell > obstacle_diameter:
            print(
                "[HiSAF][V7][WARN] flow cell "
                + f"{flow_cell:.3f} m is wider than the obstacle ({obstacle_diameter:.2f} m); "
                + "the flow field cannot resolve single-obstacle motion. "
                + "Raise HISAF_V61_FLOW_GRID."
            )
        interval_s = float(self.rollout_frame_interval_steps) * 0.02
        horizon_s = interval_s * float(self.future_steps)
        v_rel = float(os.environ.get("HISAF_V7_MAX_REL_SPEED", "3.5"))
        need = v_rel * horizon_s
        if float(self._v61_max_disp) < need:
            print(
                "[HiSAF][V7][WARN] max_disp "
                + f"{self._v61_max_disp:.2f} m < {need:.2f} m needed for {v_rel:.1f} m/s "
                + f"over the {horizon_s:.1f} s horizon; far-k targets are unreachable. "
                + "Raise HISAF_V61_MAX_DISP."
            )


class HiSAFModelV7NoRoll(HiSAFModelV7):
    """Reactive ablation: no latent rollout, no risk vector.

    HAS_ROLLOUT=False collapses the decision memory to the single current-
    observation token and zeroes the 45-dim risk input. The flow and alpha heads
    are still constructed so the state dict stays key-compatible with the V7
    family; they receive no gradient and are documented dead parameters.

    Note this ablates rollout tokens AND risk together. The middle arm that
    keeps the rollout but zeroes risk is HISAF_V6_TOKEN_SOURCE=zero at TRAINING
    time, which needs no separate class.
    """

    HAS_ROLLOUT = False


# --- self-registration (registry.py untouched) ---
from . import registry as _hisaf_registry  # noqa: E402

for _k, _cls in (
    ("hisaf_v7", HiSAFModelV7),
    ("v7", HiSAFModelV7),
    ("v7_full", HiSAFModelV7),
    ("v7_noroll", HiSAFModelV7NoRoll),
):
    _hisaf_registry._MODEL_REGISTRY[_k] = _cls
