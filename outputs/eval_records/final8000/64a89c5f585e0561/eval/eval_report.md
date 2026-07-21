# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `8`
- Scenarios: `1, 2, 3, 4, 5, 6, 7, 8`

## Aggregate

- Mean reward across scenario means: `3.989010`
- Total done count: `67427`
- Success rate per done: `0.961736`
- Collision rate per done: `0.028223`
- Out-of-road rate per done: `0.009432`
- Fall rate per done: `0.000608`
- Timeout rate per done: `0.000000`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.083477 | 8482 | 0.941523 | 0.058123 | 0.000000 | 0.000354 | 0.000000 |
| 2 | 3.240970 | 8671 | 0.939107 | 0.041172 | 0.019144 | 0.000577 | 0.000000 |
| 3 | 3.576624 | 8392 | 0.954719 | 0.029909 | 0.014657 | 0.000715 | 0.000000 |
| 4 | 3.606821 | 8006 | 0.955034 | 0.015863 | 0.027854 | 0.001249 | 0.000000 |
| 5 | 3.560688 | 9100 | 0.952088 | 0.046593 | 0.000110 | 0.001209 | 0.000000 |
| 6 | 3.064383 | 6144 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 7 | 8.202498 | 10240 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 8 | 3.576624 | 8392 | 0.954719 | 0.029909 | 0.014657 | 0.000715 | 0.000000 |
