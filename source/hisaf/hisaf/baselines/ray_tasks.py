"""Register the ray-observation tasks (retrained baselines), 2026-09-03. Import-light (string entry points).
  Isaac-HiSAF-Go2-Avoidance-VelHist-RayV8-Direct-v0            training (scenario mix via HISAF_ENABLED_SCENARIOS)
  Isaac-HiSAF-Go2-Avoidance-VelHist-Scn{16,17,18}RayV8-Direct-v0  evaluation (harness TASKFAM=RayV8)"""

import gymnasium as gym

from hisaf.tasks.direct.go2_avoidance import agents

_MOD = "hisaf.baselines.ray_policy_env"


def _reg(id_: str, cfg_cls: str):
    gym.register(
        id=id_,
        entry_point=f"{_MOD}:Go2AvoidanceRayEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{_MOD}:{cfg_cls}",
            "skrl_cfg_entry_point": f"{agents.__name__}:skrl_ppo_cfg.yaml",
        },
    )


_reg("Isaac-HiSAF-Go2-Avoidance-VelHist-RayV8-Direct-v0", "Go2AvoidanceRayV8EnvCfg")
for _scn in (16, 17, 18):
    _reg(f"Isaac-HiSAF-Go2-Avoidance-VelHist-Scn{_scn}RayV8-Direct-v0", f"Go2AvoidanceRayV8Scn{_scn}EnvCfg")
for _scn in (9, 10):
    _reg(f"Isaac-HiSAF-Go2-Avoidance-VelHist-Scn{_scn}RayV8-Direct-v0", f"Go2AvoidanceRayV8Scn{_scn}EnvCfg")
