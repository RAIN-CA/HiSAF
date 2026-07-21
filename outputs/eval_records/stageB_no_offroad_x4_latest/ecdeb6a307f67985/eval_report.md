# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-MultiDynamic-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-08_08-03-39_ppo_torch_stageB_mixed_1to8_plus9x4_flexible_anchor_no_offroad_from_final_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Scenarios: `9, 10`

## Aggregate

- Mean reward across scenario means: `1.509699`
- Total done count: `16705`
- Success rate per done: `0.818138`
- Collision rate per done: `0.154744`
- Out-of-road rate per done: `0.043939`
- Fall rate per done: `0.026878`
- Timeout rate per done: `0.000239`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 9 | 1.568278 | 8294 | 0.867012 | 0.109477 | 0.041596 | 0.023149 | 0.000362 |
| 10 | 1.451121 | 8411 | 0.769944 | 0.199382 | 0.046249 | 0.030555 | 0.000119 |
