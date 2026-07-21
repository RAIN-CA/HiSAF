# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `2`
- Scenarios: `1, 2, 3, 4, 5, 6, 7, 8`

## Aggregate

- Mean reward across scenario means: `4.059121`
- Total done count: `67895`
- Success rate per done: `0.964592`
- Collision rate per done: `0.028780`
- Out-of-road rate per done: `0.006436`
- Fall rate per done: `0.000236`
- Timeout rate per done: `0.000000`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.156575 | 8634 | 0.935488 | 0.064512 | 0.000000 | 0.000000 | 0.000000 |
| 2 | 3.303120 | 8793 | 0.939839 | 0.050722 | 0.009212 | 0.000569 | 0.000000 |
| 3 | 3.677403 | 8407 | 0.962293 | 0.026882 | 0.010349 | 0.000476 | 0.000000 |
| 4 | 3.774259 | 8124 | 0.966273 | 0.011324 | 0.022403 | 0.000000 | 0.000000 |
| 5 | 3.586414 | 9146 | 0.955172 | 0.044500 | 0.000000 | 0.000328 | 0.000000 |
| 6 | 3.094416 | 6144 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 7 | 8.203378 | 10240 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 8 | 3.677403 | 8407 | 0.962293 | 0.026882 | 0.010349 | 0.000476 | 0.000000 |
