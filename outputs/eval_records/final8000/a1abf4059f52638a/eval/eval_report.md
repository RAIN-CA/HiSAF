# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-DynamicTransfer-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `1`
- Scenarios: `11, 12, 13, 14`

## Aggregate

- Mean reward across scenario means: `3.134412`
- Total done count: `34951`
- Success rate per done: `0.925496`
- Collision rate per done: `0.064576`
- Out-of-road rate per done: `0.006409`
- Fall rate per done: `0.003519`
- Timeout rate per done: `0.000000`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | 3.008560 | 8419 | 0.915311 | 0.071980 | 0.005464 | 0.007246 | 0.000000 |
| 12 | 3.483829 | 9606 | 0.988028 | 0.011972 | 0.000000 | 0.000000 | 0.000000 |
| 13 | 2.981521 | 8409 | 0.871685 | 0.114520 | 0.007849 | 0.005946 | 0.000000 |
| 14 | 3.063739 | 8517 | 0.918164 | 0.067277 | 0.013150 | 0.001409 | 0.000000 |
