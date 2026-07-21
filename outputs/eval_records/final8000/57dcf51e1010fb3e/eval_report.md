# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `8`
- Scenarios: `1, 2, 3, 4, 5, 6, 7, 8`

## Aggregate

- Mean reward across scenario means: `3.988624`
- Total done count: `67467`
- Success rate per done: `0.960395`
- Collision rate per done: `0.030533`
- Out-of-road rate per done: `0.008211`
- Fall rate per done: `0.000875`
- Timeout rate per done: `0.000000`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.075950 | 8524 | 0.933013 | 0.066753 | 0.000000 | 0.000235 | 0.000000 |
| 2 | 3.237243 | 8659 | 0.938561 | 0.043654 | 0.016861 | 0.001039 | 0.000000 |
| 3 | 3.573615 | 8398 | 0.953799 | 0.031555 | 0.012622 | 0.002024 | 0.000000 |
| 4 | 3.617953 | 7975 | 0.961003 | 0.013542 | 0.024451 | 0.001003 | 0.000000 |
| 5 | 3.551605 | 9129 | 0.947201 | 0.052032 | 0.000110 | 0.000657 | 0.000000 |
| 6 | 3.066130 | 6144 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 7 | 8.212882 | 10240 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 8 | 3.573615 | 8398 | 0.953799 | 0.031555 | 0.012622 | 0.002024 | 0.000000 |
