# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-MultiDynamic-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Scenarios: `1, 2, 3, 4, 5, 6, 7, 8`

## Aggregate

- Mean reward across scenario means: `3.992683`
- Total done count: `69233`
- Success rate per done: `0.935277`
- Collision rate per done: `0.060607`
- Out-of-road rate per done: `0.003091`
- Fall rate per done: `0.001040`
- Timeout rate per done: `0.000000`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.074250 | 9244 | 0.830376 | 0.169299 | 0.000000 | 0.000325 | 0.000000 |
| 2 | 3.239554 | 8886 | 0.910533 | 0.075400 | 0.014067 | 0.000113 | 0.000000 |
| 3 | 3.580785 | 8593 | 0.939486 | 0.055510 | 0.002909 | 0.002095 | 0.000000 |
| 4 | 3.626666 | 8240 | 0.942354 | 0.049879 | 0.004733 | 0.003034 | 0.000000 |
| 5 | 3.544457 | 9293 | 0.935112 | 0.064134 | 0.000000 | 0.000753 | 0.000000 |
| 6 | 3.085385 | 6144 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 7 | 8.209580 | 10240 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 8 | 3.580785 | 8593 | 0.939486 | 0.055510 | 0.002909 | 0.002095 | 0.000000 |
