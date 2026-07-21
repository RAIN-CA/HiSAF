# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-DynamicTransfer-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `4`
- Scenarios: `11, 12, 13, 14`

## Aggregate

- Mean reward across scenario means: `3.123007`
- Total done count: `34772`
- Success rate per done: `0.930087`
- Collision rate per done: `0.060278`
- Out-of-road rate per done: `0.005838`
- Fall rate per done: `0.003739`
- Timeout rate per done: `0.000058`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | 2.998508 | 8355 | 0.920527 | 0.070616 | 0.003950 | 0.004907 | 0.000000 |
| 12 | 3.493878 | 9679 | 0.983263 | 0.016427 | 0.000207 | 0.000103 | 0.000000 |
| 13 | 2.957377 | 8343 | 0.880738 | 0.102241 | 0.009109 | 0.007671 | 0.000240 |
| 14 | 3.042263 | 8395 | 0.927338 | 0.058845 | 0.010959 | 0.002859 | 0.000000 |
