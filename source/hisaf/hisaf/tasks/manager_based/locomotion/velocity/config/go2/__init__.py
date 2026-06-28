# Copyright (c) 2026
# HiSAF: High-Frequency Safety Adaptation for VLA-Controlled Robots
#
# This task is a clean project-local copy of the official IsaacLab
# Unitree Go2 flat velocity task. Keep the official IsaacLab task untouched.

import gymnasium as gym

gym.register(
    id="HiSAF-Velocity-Flat-Unitree-Go2-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "hisaf.tasks.manager_based.locomotion.velocity.config.go2.flat_env_cfg:UnitreeGo2FlatEnvCfg",
        "skrl_cfg_entry_point": "hisaf.tasks.manager_based.locomotion.velocity.config.go2:skrl_flat_ppo_cfg.yaml",
    },
)
