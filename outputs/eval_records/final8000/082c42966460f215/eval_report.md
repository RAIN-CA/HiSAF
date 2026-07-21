# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-DynamicTransfer-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `4`
- Scenarios: `11, 12, 13, 14`

## Aggregate

- Mean reward across scenario means: `3.122226`
- Total done count: `34749`
- Success rate per done: `0.931451`
- Collision rate per done: `0.059455`
- Out-of-road rate per done: `0.005583`
- Fall rate per done: `0.003482`
- Timeout rate per done: `0.000029`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | 2.987109 | 8319 | 0.921866 | 0.067556 | 0.003366 | 0.007212 | 0.000000 |
| 12 | 3.489869 | 9668 | 0.983140 | 0.016756 | 0.000103 | 0.000000 | 0.000000 |
| 13 | 2.958908 | 8343 | 0.883615 | 0.102841 | 0.007312 | 0.006233 | 0.000000 |
| 14 | 3.053019 | 8419 | 0.928970 | 0.057489 | 0.012353 | 0.001069 | 0.000119 |
