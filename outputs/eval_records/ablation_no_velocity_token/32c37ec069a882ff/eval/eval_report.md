# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_configurable`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-11_11-45-07_ppo_torch_ablation_no_velocity_token_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `1`
- Scenarios: `1, 2, 3, 4, 5, 6, 7, 8`

## Aggregate

- Mean reward across scenario means: `3.906245`
- Total done count: `67743`
- Success rate per done: `0.913467`
- Collision rate per done: `0.056301`
- Out-of-road rate per done: `0.020917`
- Fall rate per done: `0.009315`
- Timeout rate per done: `0.000000`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.006684 | 8557 | 0.902419 | 0.097581 | 0.000000 | 0.000000 | 0.000000 |
| 2 | 3.064546 | 9157 | 0.812821 | 0.169597 | 0.012340 | 0.005242 | 0.000000 |
| 3 | 3.501582 | 8381 | 0.924233 | 0.041403 | 0.015392 | 0.018971 | 0.000000 |
| 4 | 3.281380 | 8606 | 0.942366 | 0.056472 | 0.000116 | 0.001046 | 0.000000 |
| 5 | 3.699728 | 8058 | 0.906180 | 0.030529 | 0.031894 | 0.031397 | 0.000000 |
| 6 | 2.984878 | 6363 | 0.875688 | 0.000000 | 0.123841 | 0.000471 | 0.000000 |
| 7 | 8.209580 | 10240 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 8 | 3.501582 | 8381 | 0.924233 | 0.041403 | 0.015392 | 0.018971 | 0.000000 |
