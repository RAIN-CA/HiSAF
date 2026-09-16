"""Register the REASAN-v2 baseline tasks on the V8 evaluation protocol (2026-09-02).

Import-light on purpose (string entry points, like hisaf/tasks/direct/go2_avoidance/__init__.py):
safe to import before AppLauncher. The old "Isaac-HiSAF-Go2-Avoidance-REASAN-v0" (register_task.py)
is left untouched. Task ids follow the harness convention  Scn{16,17,18}{TASKFAM}  with TASKFAM=REASANv2.
"""

import gymnasium as gym

from hisaf.tasks.direct.go2_avoidance import agents

_MOD = "hisaf.reasan_compat.go2_avoidance_env_reasan_v2"

for _scn in (16, 17, 18):
    gym.register(
        id=f"Isaac-HiSAF-Go2-Avoidance-VelHist-Scn{_scn}REASANv2-Direct-v0",
        entry_point=f"{_MOD}:Go2AvoidanceEnvREASANv2",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{_MOD}:Go2AvoidanceREASANv2Scn{_scn}EnvCfg",
            "skrl_cfg_entry_point": f"{agents.__name__}:skrl_ppo_cfg.yaml",
        },
    )
