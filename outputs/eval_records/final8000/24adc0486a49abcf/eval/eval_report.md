# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-DynamicTransfer-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `8`
- Scenarios: `11, 12, 13, 14`

## Aggregate

- Mean reward across scenario means: `3.114661`
- Total done count: `34838`
- Success rate per done: `0.928096`
- Collision rate per done: `0.061628`
- Out-of-road rate per done: `0.006171`
- Fall rate per done: `0.004047`
- Timeout rate per done: `0.000057`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | 2.981883 | 8359 | 0.918292 | 0.072616 | 0.002273 | 0.006819 | 0.000000 |
| 12 | 3.499118 | 9800 | 0.971327 | 0.026429 | 0.002143 | 0.000102 | 0.000000 |
| 13 | 2.946817 | 8289 | 0.886355 | 0.101339 | 0.006635 | 0.005550 | 0.000121 |
| 14 | 3.030827 | 8390 | 0.928605 | 0.052563 | 0.014303 | 0.004410 | 0.000119 |
