# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_configurable`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-18_18-43-50_ppo_torch_ablation_no_velocity_token_no_future_rollout_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `1`
- Scenarios: `1, 2, 3, 4, 5, 6, 7, 8`

## Aggregate

- Mean reward across scenario means: `2.840834`
- Total done count: `61862`
- Success rate per done: `0.789919`
- Collision rate per done: `0.160260`
- Out-of-road rate per done: `0.000259`
- Fall rate per done: `0.001018`
- Timeout rate per done: `0.048544`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.241928 | 2863 | 0.208523 | 0.476423 | 0.000000 | 0.003493 | 0.311561 |
| 2 | 2.696318 | 8205 | 0.873370 | 0.117733 | 0.000122 | 0.000488 | 0.008288 |
| 3 | 3.071008 | 9615 | 0.803952 | 0.194696 | 0.000208 | 0.001144 | 0.000000 |
| 4 | 3.060725 | 9660 | 0.792340 | 0.206625 | 0.000311 | 0.000725 | 0.000000 |
| 5 | 3.078813 | 9607 | 0.806599 | 0.190486 | 0.000833 | 0.002082 | 0.000000 |
| 6 | -0.702563 | 2057 | 0.000000 | 0.006806 | 0.000000 | 0.000000 | 0.993194 |
| 7 | 8.209435 | 10240 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 8 | 3.071008 | 9615 | 0.803952 | 0.194696 | 0.000208 | 0.001144 | 0.000000 |
