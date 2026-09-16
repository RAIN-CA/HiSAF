"""Register the encounter-synchronised evaluation tasks (2026-09-05). Import-light (string entry points).
  Scn{16,17,18}OracleV8Sync : HiSAF V8 env (+ classical / noadapter via HISAF_EVAL_POLICY) with the sync protocol
  Scn{16,17,18}RayV8Sync    : C2-ray env with the sync protocol
Harness: TASKFAM_SUFFIX=Sync (run_baseline_matrix.sh / run_v8_matrix_x.sh with EVAL_ENTRY=scripts/skrl/eval_baseline.py)."""

import gymnasium as gym

from hisaf.tasks.direct.go2_avoidance import agents

_ENV = "hisaf.baselines.sync_arrival"
_V8CFG = "hisaf.tasks.direct.go2_avoidance.go2_avoidance_v8_env"
_RAYCFG = "hisaf.baselines.ray_policy_env"
_REASANCFG = "hisaf.reasan_compat.go2_avoidance_env_reasan_v2"


def _reg(id_: str, entry: str, cfg: str):
    gym.register(id=id_, entry_point=entry, disable_env_checker=True,
                 kwargs={"env_cfg_entry_point": cfg, "skrl_cfg_entry_point": f"{agents.__name__}:skrl_ppo_cfg.yaml"})


for _scn in (16, 17, 18):
    _reg(f"Isaac-HiSAF-Go2-Avoidance-VelHist-Scn{_scn}OracleV8Sync-Direct-v0", f"{_ENV}:Go2AvoidanceV8SyncEnv", f"{_V8CFG}:Go2AvoidanceV8Scn{_scn}OracleEnvCfg")
    _reg(f"Isaac-HiSAF-Go2-Avoidance-VelHist-Scn{_scn}RayV8Sync-Direct-v0", f"{_ENV}:Go2AvoidanceRaySyncEnv", f"{_RAYCFG}:Go2AvoidanceRayV8Scn{_scn}EnvCfg")
    _reg(f"Isaac-HiSAF-Go2-Avoidance-VelHist-Scn{_scn}REASANv2Sync-Direct-v0", f"{_ENV}:Go2AvoidanceREASANv2SyncEnv", f"{_REASANCFG}:Go2AvoidanceREASANv2Scn{_scn}EnvCfg")

# scn19 occluded crosser (Oracle/BEV family only; used by the w/o-rollout occlusion probe)
_reg("Isaac-HiSAF-Go2-Avoidance-VelHist-Scn19OracleV8Sync-Direct-v0", f"{_ENV}:Go2AvoidanceV8SyncEnv", f"{_V8CFG}:Go2AvoidanceV8Scn19OccludedOracleEnvCfg")

_reg("Isaac-HiSAF-Go2-Avoidance-VelHist-Scn20OracleV8Sync-Direct-v0", f"{_ENV}:Go2AvoidanceV8SyncEnv", f"{_V8CFG}:Go2AvoidanceV8Scn20GatedOracleEnvCfg")

# god-view front-end ablation under the synchronised protocol (cfg switch only; same env class)
for _scn in (16, 17, 18):
    _reg(f"Isaac-HiSAF-Go2-Avoidance-VelHist-Scn{_scn}OracleV8GodviewSync-Direct-v0", f"{_ENV}:Go2AvoidanceV8SyncEnv", f"{_V8CFG}:Go2AvoidanceV8Scn{_scn}GodviewOracleEnvCfg")
