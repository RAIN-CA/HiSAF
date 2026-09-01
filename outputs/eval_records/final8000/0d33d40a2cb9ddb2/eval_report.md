# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-DynamicTransfer-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `1`
- Scenarios: `11, 12, 13, 14`

## Aggregate

- Mean reward across scenario means: `3.131762`
- Total done count: `34931`
- Success rate per done: `0.924279`
- Collision rate per done: `0.066445`
- Out-of-road rate per done: `0.005611`
- Fall rate per done: `0.003607`
- Timeout rate per done: `0.000057`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | 3.006352 | 8377 | 0.919661 | 0.068402 | 0.004656 | 0.007162 | 0.000119 |
| 12 | 3.479012 | 9593 | 0.987074 | 0.012718 | 0.000208 | 0.000000 | 0.000000 |
| 13 | 2.980472 | 8444 | 0.865467 | 0.121270 | 0.007342 | 0.005921 | 0.000000 |
| 14 | 3.061211 | 8517 | 0.916402 | 0.070682 | 0.010919 | 0.001879 | 0.000117 |
