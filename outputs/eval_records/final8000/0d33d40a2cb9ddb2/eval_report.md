# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-DynamicTransfer-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `1`
- Scenarios: `11, 12, 13, 14`

## Aggregate

- Mean reward across scenario means: `3.133419`
- Total done count: `34933`
- Success rate per done: `0.927089`
- Collision rate per done: `0.062920`
- Out-of-road rate per done: `0.006441`
- Fall rate per done: `0.003521`
- Timeout rate per done: `0.000057`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | 3.006858 | 8406 | 0.917678 | 0.068879 | 0.005710 | 0.007733 | 0.000000 |
| 12 | 3.477969 | 9599 | 0.986353 | 0.013647 | 0.000000 | 0.000000 | 0.000000 |
| 13 | 2.989125 | 8390 | 0.880453 | 0.106079 | 0.007867 | 0.005602 | 0.000119 |
| 14 | 3.059724 | 8538 | 0.915554 | 0.070040 | 0.013001 | 0.001288 | 0.000117 |
