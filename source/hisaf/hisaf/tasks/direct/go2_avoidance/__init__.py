import gymnasium as gym

from . import agents


def _register(id_: str, cfg_entry: str):
    gym.register(
        id=id_,
        entry_point="hisaf.tasks.direct.go2_avoidance.go2_avoidance_env:Go2AvoidanceEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": cfg_entry,
            "skrl_cfg_entry_point": f"{agents.__name__}:skrl_ppo_cfg.yaml",
        },
    )


_register(
    "Isaac-HiSAF-Go2-Avoidance-Direct-v0",
    "hisaf.tasks.direct.go2_avoidance.go2_avoidance_env:Go2AvoidanceEnvCfg",
)

_register(
    "Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0",
    "hisaf.tasks.direct.go2_avoidance.go2_avoidance_env:Go2AvoidanceVelHistoryEnvCfg",
)

_register(
    "Isaac-HiSAF-Go2-Static-Danger-Start-Direct-v0",
    "hisaf.tasks.direct.go2_avoidance.go2_avoidance_env:Go2AvoidanceStaticDangerStartEnvCfg",
)

_register(
    "Isaac-HiSAF-Go2-Clear-Straight-Strict-Direct-v0",
    "hisaf.tasks.direct.go2_avoidance.go2_avoidance_env:Go2AvoidanceClearStraightStrictEnvCfg",
)

_register(
    "Isaac-HiSAF-Go2-Dynamic-Algo-Risk-Direct-v0",
    "hisaf.tasks.direct.go2_avoidance.go2_avoidance_env:Go2AvoidanceDynamicAlgoRiskEnvCfg",
)

_register(
    "Isaac-HiSAF-Go2-Avoidance-DynamicTransfer-VelHist-Direct-v0",
    "hisaf.tasks.direct.go2_avoidance.go2_avoidance_env:Go2AvoidanceDynamicTransferVelHistoryEnvCfg",
)

_register(
    "Isaac-HiSAF-Go2-Avoidance-MultiDynamic-VelHist-Direct-v0",
    "hisaf.tasks.direct.go2_avoidance.go2_avoidance_env:Go2AvoidanceMultiDynamicVelHistoryEnvCfg",
)
