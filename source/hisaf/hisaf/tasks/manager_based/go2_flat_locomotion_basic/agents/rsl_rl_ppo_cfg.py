from __future__ import annotations

from isaaclab_tasks.manager_based.locomotion.velocity.config.go2.agents.rsl_rl_ppo_cfg import (
    UnitreeGo2FlatPPORunnerCfg,
)


class HiSAFGo2FlatLocomotionBasicPPORunnerCfg(UnitreeGo2FlatPPORunnerCfg):
    """RSL-RL PPO config for HiSAF Go2 flat locomotion basic task."""

    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "hisaf_go2_flat_locomotion_basic"
