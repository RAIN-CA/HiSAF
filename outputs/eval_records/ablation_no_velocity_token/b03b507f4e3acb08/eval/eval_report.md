# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-DynamicTransfer-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_configurable`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-11_11-45-07_ppo_torch_ablation_no_velocity_token_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `1`
- Scenarios: `11, 12, 13, 14`

## Aggregate

- Mean reward across scenario means: `3.087469`
- Total done count: `34078`
- Success rate per done: `0.915517`
- Collision rate per done: `0.065174`
- Out-of-road rate per done: `0.011620`
- Fall rate per done: `0.007688`
- Timeout rate per done: `0.000000`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | 3.161907 | 8618 | 0.931771 | 0.062079 | 0.000696 | 0.005454 | 0.000000 |
| 12 | 3.117480 | 8759 | 0.905126 | 0.060509 | 0.029341 | 0.005023 | 0.000000 |
| 13 | 2.937548 | 8330 | 0.875870 | 0.113085 | 0.001921 | 0.009124 | 0.000000 |
| 14 | 3.132939 | 8371 | 0.949110 | 0.025564 | 0.013977 | 0.011349 | 0.000000 |
