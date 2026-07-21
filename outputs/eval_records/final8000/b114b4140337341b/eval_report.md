# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-MultiDynamic-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Scenarios: `1, 2, 3, 4, 5, 6, 7, 8`

## Aggregate

- Mean reward across scenario means: `3.991374`
- Total done count: `69172`
- Success rate per done: `0.938140`
- Collision rate per done: `0.058102`
- Out-of-road rate per done: `0.002790`
- Fall rate per done: `0.000940`
- Timeout rate per done: `0.000029`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.082219 | 9203 | 0.841030 | 0.158861 | 0.000000 | 0.000109 | 0.000000 |
| 2 | 3.236939 | 8838 | 0.914687 | 0.070378 | 0.014483 | 0.000453 | 0.000000 |
| 3 | 3.575887 | 8606 | 0.940855 | 0.055310 | 0.001743 | 0.002092 | 0.000000 |
| 4 | 3.613549 | 8229 | 0.944222 | 0.049702 | 0.003889 | 0.001944 | 0.000243 |
| 5 | 3.555662 | 9306 | 0.937137 | 0.061681 | 0.000322 | 0.000860 | 0.000000 |
| 6 | 3.090393 | 6144 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 7 | 8.200458 | 10240 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 8 | 3.575887 | 8606 | 0.940855 | 0.055310 | 0.001743 | 0.002092 | 0.000000 |
