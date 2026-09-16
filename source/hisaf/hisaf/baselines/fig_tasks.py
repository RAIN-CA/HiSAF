"""Register the figure-shoot task (import-light, string entry points; see sync_tasks.py).
Harness: TASKFAM_SUFFIX=SyncCam HISAF_FIGURE_CAM=1 with EVAL_ENTRY=scripts/skrl/eval_baseline.py."""
import gymnasium as gym
from hisaf.tasks.direct.go2_avoidance import agents

gym.register(
    id="Isaac-HiSAF-Go2-Avoidance-VelHist-Scn17OracleV8SyncCam-Direct-v0",
    entry_point="hisaf.baselines.fig_env:Go2AvoidanceV8SyncCamEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": "hisaf.baselines.fig_env_cfg:Go2AvoidanceV8Scn17OracleCamEnvCfg",
            "skrl_cfg_entry_point": f"{agents.__name__}:skrl_ppo_cfg.yaml"},
)
gym.register(
    id="Isaac-HiSAF-Go2-Avoidance-VelHist-Scn16OracleV8SyncCam-Direct-v0",
    entry_point="hisaf.baselines.fig_env:Go2AvoidanceV8SyncCamEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": "hisaf.baselines.fig_env_cfg:Go2AvoidanceV8Scn16OracleCamEnvCfg",
            "skrl_cfg_entry_point": f"{agents.__name__}:skrl_ppo_cfg.yaml"},
)
