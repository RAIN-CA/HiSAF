# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-DynamicTransfer-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `8`
- Scenarios: `11, 12, 13, 14`

## Aggregate

- Mean reward across scenario means: `3.108569`
- Total done count: `34775`
- Success rate per done: `0.927477`
- Collision rate per done: `0.061193`
- Out-of-road rate per done: `0.007275`
- Fall rate per done: `0.003997`
- Timeout rate per done: `0.000058`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | 2.968496 | 8298 | 0.921306 | 0.067968 | 0.004338 | 0.006267 | 0.000121 |
| 12 | 3.490241 | 9773 | 0.969917 | 0.028650 | 0.001433 | 0.000000 | 0.000000 |
| 13 | 2.943986 | 8299 | 0.885769 | 0.099651 | 0.008194 | 0.006266 | 0.000120 |
| 14 | 3.031551 | 8405 | 0.925402 | 0.054372 | 0.016062 | 0.004164 | 0.000000 |
