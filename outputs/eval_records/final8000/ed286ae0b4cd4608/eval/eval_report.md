# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-DynamicTransfer-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `4`
- Scenarios: `11, 12, 13, 14`

## Aggregate

- Mean reward across scenario means: `3.121653`
- Total done count: `34776`
- Success rate per done: `0.927364`
- Collision rate per done: `0.062543`
- Out-of-road rate per done: `0.006154`
- Fall rate per done: `0.003968`
- Timeout rate per done: `0.000000`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | 2.994294 | 8326 | 0.921811 | 0.067379 | 0.004444 | 0.006366 | 0.000000 |
| 12 | 3.491887 | 9672 | 0.983664 | 0.016232 | 0.000103 | 0.000000 | 0.000000 |
| 13 | 2.949942 | 8338 | 0.872511 | 0.110698 | 0.009235 | 0.007676 | 0.000000 |
| 14 | 3.050491 | 8440 | 0.922512 | 0.063270 | 0.011730 | 0.002488 | 0.000000 |
