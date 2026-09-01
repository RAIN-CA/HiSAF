from __future__ import annotations

from isaaclab_tasks.manager_based.locomotion.velocity.config.go2.agents.rsl_rl_ppo_cfg import (
    UnitreeGo2FlatPPORunnerCfg,
)


class HiSAFGo2FlatLocomotionBasicPPORunnerCfg(UnitreeGo2FlatPPORunnerCfg):
    """RSL-RL PPO config for HiSAF Go2 flat locomotion basic task."""

    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "hisaf_go2_flat_locomotion_basic"

        # Stabilize the critic: normalize observations for actor and critic so the
        # value-function loss cannot diverge to inf on long / high-speed runs.
        # (empirical_normalization is deprecated; use the policy-level knobs.)
        if hasattr(self.policy, "actor_obs_normalization"):
            self.policy.actor_obs_normalization = True
        if hasattr(self.policy, "critic_obs_normalization"):
            self.policy.critic_obs_normalization = True
        self.algorithm.max_grad_norm = 1.0
