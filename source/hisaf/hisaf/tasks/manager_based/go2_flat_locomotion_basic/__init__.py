from __future__ import annotations

import gymnasium as gym


_RSL_RL_CFG = (
    "hisaf.tasks.manager_based.go2_flat_locomotion_basic.agents."
    "rsl_rl_ppo_cfg:HiSAFGo2FlatLocomotionBasicPPORunnerCfg"
)


def _register_basic_task(
    *,
    task_id: str,
    env_cfg_class: str,
) -> None:
    gym.register(
        id=task_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": (
                "hisaf.tasks.manager_based.go2_flat_locomotion_basic."
                f"go2_flat_locomotion_basic_env_cfg:{env_cfg_class}"
            ),
            "rsl_rl_cfg_entry_point": _RSL_RL_CFG,
        },
    )


_register_basic_task(
    task_id="Isaac-HiSAF-Go2-Flat-Locomotion-Basic-v0",
    env_cfg_class="HiSAFGo2FlatLocomotionBasicEnvCfg",
)

_register_basic_task(
    task_id="Isaac-HiSAF-Go2-Flat-Locomotion-Basic-Play-v0",
    env_cfg_class="HiSAFGo2FlatLocomotionBasicEnvCfg_PLAY",
)

_register_basic_task(
    task_id="Isaac-HiSAF-Go2-Flat-Locomotion-Basic-1ms-v0",
    env_cfg_class="HiSAFGo2FlatLocomotionBasic1msEnvCfg",
)

_register_basic_task(
    task_id="Isaac-HiSAF-Go2-Flat-Locomotion-Basic-1ms-Play-v0",
    env_cfg_class="HiSAFGo2FlatLocomotionBasic1msEnvCfg_PLAY",
)

_register_basic_task(
    task_id="Isaac-HiSAF-Go2-Flat-Locomotion-Basic-2ms-v0",
    env_cfg_class="HiSAFGo2FlatLocomotionBasic2msEnvCfg",
)

_register_basic_task(
    task_id="Isaac-HiSAF-Go2-Flat-Locomotion-Basic-2ms-Play-v0",
    env_cfg_class="HiSAFGo2FlatLocomotionBasic2msEnvCfg_PLAY",
)

_register_basic_task(
    task_id="Isaac-HiSAF-Go2-Flat-Locomotion-Basic-3ms-v0",
    env_cfg_class="HiSAFGo2FlatLocomotionBasic3msEnvCfg",
)

_register_basic_task(
    task_id="Isaac-HiSAF-Go2-Flat-Locomotion-Basic-3ms-Play-v0",
    env_cfg_class="HiSAFGo2FlatLocomotionBasic3msEnvCfg_PLAY",
)
