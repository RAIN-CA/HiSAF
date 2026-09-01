import gymnasium as gym

from . import agents

gym.register(
    id="Isaac-HiSAF-Go2-Avoidance-Direct-v0",
    entry_point="hisaf.tasks.direct.go2_avoidance.go2_avoidance_env:Go2AvoidanceEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "hisaf.tasks.direct.go2_avoidance.go2_avoidance_env:Go2AvoidanceEnvCfg",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_ppo_cfg.yaml",
    },
)
