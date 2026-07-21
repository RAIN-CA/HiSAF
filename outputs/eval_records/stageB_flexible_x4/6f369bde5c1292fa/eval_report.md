# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-MultiDynamic-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-07_01-09-22_ppo_torch_stageB_mixed_1to8_plus9x4_flexible_anchor_from_final_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Scenarios: `9, 10`

## Aggregate

- Mean reward across scenario means: `2.853421`
- Total done count: `19440`
- Success rate per done: `0.688940`
- Collision rate per done: `0.117335`
- Out-of-road rate per done: `0.188426`
- Fall rate per done: `0.005761`
- Timeout rate per done: `0.000154`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 9 | 2.965388 | 9699 | 0.740076 | 0.072894 | 0.184555 | 0.002578 | 0.000206 |
| 10 | 2.741454 | 9741 | 0.638025 | 0.161585 | 0.192280 | 0.008931 | 0.000103 |
