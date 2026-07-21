# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt`
- Num envs: `64`
- Steps per scenario: `300`
- Action hold: `1`
- Scenarios: `1, 2, 3, 4, 5, 6, 7, 8`

## Aggregate

- Mean reward across scenario means: `3.842634`
- Total done count: `512`
- Success rate per done: `0.986328`
- Collision rate per done: `0.011719`
- Out-of-road rate per done: `0.001953`
- Fall rate per done: `0.000000`
- Timeout rate per done: `0.000000`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2.957576 | 64 | 0.953125 | 0.046875 | 0.000000 | 0.000000 | 0.000000 |
| 2 | 3.047399 | 64 | 0.953125 | 0.046875 | 0.000000 | 0.000000 | 0.000000 |
| 3 | 3.345960 | 64 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 4 | 3.384863 | 64 | 0.984375 | 0.000000 | 0.015625 | 0.000000 | 0.000000 |
| 5 | 3.276237 | 64 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 6 | 3.441195 | 64 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 7 | 7.941878 | 64 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 8 | 3.345960 | 64 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
