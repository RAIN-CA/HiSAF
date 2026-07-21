# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `2`
- Scenarios: `1, 2, 3, 4, 5, 6, 7, 8`

## Aggregate

- Mean reward across scenario means: `4.064646`
- Total done count: `67973`
- Success rate per done: `0.966207`
- Collision rate per done: `0.027673`
- Out-of-road rate per done: `0.005841`
- Fall rate per done: `0.000280`
- Timeout rate per done: `0.000000`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.160988 | 8625 | 0.936928 | 0.062957 | 0.000000 | 0.000116 | 0.000000 |
| 2 | 3.306950 | 8759 | 0.946227 | 0.043955 | 0.009362 | 0.000457 | 0.000000 |
| 3 | 3.681947 | 8416 | 0.962690 | 0.026854 | 0.010100 | 0.000356 | 0.000000 |
| 4 | 3.782119 | 8130 | 0.970849 | 0.011193 | 0.017712 | 0.000246 | 0.000000 |
| 5 | 3.603488 | 9243 | 0.954885 | 0.044358 | 0.000108 | 0.000649 | 0.000000 |
| 6 | 3.093338 | 6144 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 7 | 8.206394 | 10240 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 8 | 3.681947 | 8416 | 0.962690 | 0.026854 | 0.010100 | 0.000356 | 0.000000 |
