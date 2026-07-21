# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-DynamicTransfer-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `2`
- Scenarios: `11, 12, 13, 14`

## Aggregate

- Mean reward across scenario means: `3.125170`
- Total done count: `34881`
- Success rate per done: `0.925518`
- Collision rate per done: `0.065222`
- Out-of-road rate per done: `0.006078`
- Fall rate per done: `0.003154`
- Timeout rate per done: `0.000029`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | 2.989906 | 8384 | 0.911379 | 0.073593 | 0.007395 | 0.007634 | 0.000000 |
| 12 | 3.483668 | 9577 | 0.990394 | 0.009606 | 0.000000 | 0.000000 | 0.000000 |
| 13 | 2.978731 | 8416 | 0.876188 | 0.112880 | 0.006179 | 0.004634 | 0.000119 |
| 14 | 3.048377 | 8504 | 0.915216 | 0.072437 | 0.011524 | 0.000823 | 0.000000 |
