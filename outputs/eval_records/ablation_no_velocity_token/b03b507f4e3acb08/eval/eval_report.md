# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-DynamicTransfer-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_configurable`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-11_11-45-07_ppo_torch_ablation_no_velocity_token_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `1`
- Scenarios: `11, 12, 13, 14`

## Aggregate

- Mean reward across scenario means: `3.090019`
- Total done count: `34110`
- Success rate per done: `0.916212`
- Collision rate per done: `0.063676`
- Out-of-road rate per done: `0.010994`
- Fall rate per done: `0.009088`
- Timeout rate per done: `0.000029`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | 3.158257 | 8651 | 0.927176 | 0.065773 | 0.000000 | 0.007051 | 0.000000 |
| 12 | 3.120892 | 8770 | 0.904675 | 0.059863 | 0.029190 | 0.006271 | 0.000000 |
| 13 | 2.943612 | 8322 | 0.880437 | 0.105984 | 0.001562 | 0.011896 | 0.000120 |
| 14 | 3.137316 | 8367 | 0.952552 | 0.023425 | 0.012669 | 0.011354 | 0.000000 |
