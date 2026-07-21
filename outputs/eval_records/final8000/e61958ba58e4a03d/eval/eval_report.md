# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-DynamicTransfer-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `1`
- Scenarios: `11, 12, 13, 14`

## Aggregate

- Mean reward across scenario means: `3.134975`
- Total done count: `34932`
- Success rate per done: `0.927173`
- Collision rate per done: `0.063924`
- Out-of-road rate per done: `0.005525`
- Fall rate per done: `0.003378`
- Timeout rate per done: `0.000000`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | 3.011478 | 8394 | 0.916011 | 0.072194 | 0.004051 | 0.007744 | 0.000000 |
| 12 | 3.485215 | 9627 | 0.986912 | 0.013088 | 0.000000 | 0.000000 | 0.000000 |
| 13 | 2.977144 | 8408 | 0.872740 | 0.114891 | 0.007255 | 0.005114 | 0.000000 |
| 14 | 3.066065 | 8503 | 0.924380 | 0.062919 | 0.011525 | 0.001176 | 0.000000 |
