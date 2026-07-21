# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-DynamicTransfer-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `2`
- Scenarios: `11, 12, 13, 14`

## Aggregate

- Mean reward across scenario means: `3.130527`
- Total done count: `34852`
- Success rate per done: `0.928067`
- Collision rate per done: `0.063468`
- Out-of-road rate per done: `0.005050`
- Fall rate per done: `0.003357`
- Timeout rate per done: `0.000057`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | 2.997137 | 8379 | 0.914906 | 0.071488 | 0.005848 | 0.007757 | 0.000000 |
| 12 | 3.483869 | 9576 | 0.991855 | 0.008041 | 0.000104 | 0.000000 | 0.000000 |
| 13 | 2.982033 | 8405 | 0.875431 | 0.113147 | 0.006068 | 0.005235 | 0.000119 |
| 14 | 3.059068 | 8492 | 0.921220 | 0.068888 | 0.008832 | 0.000942 | 0.000118 |
