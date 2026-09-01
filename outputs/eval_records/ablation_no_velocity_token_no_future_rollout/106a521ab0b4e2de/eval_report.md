# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_configurable`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-18_18-43-50_ppo_torch_ablation_no_velocity_token_no_future_rollout_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `1`
- Scenarios: `1, 2, 3, 4, 5, 6, 7, 8`

## Aggregate

- Mean reward across scenario means: `2.853493`
- Total done count: `62179`
- Success rate per done: `0.790219`
- Collision rate per done: `0.159684`
- Out-of-road rate per done: `0.000080`
- Fall rate per done: `0.001174`
- Timeout rate per done: `0.048843`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.250642 | 2920 | 0.206849 | 0.475342 | 0.000000 | 0.003767 | 0.314041 |
| 2 | 2.735723 | 8289 | 0.872844 | 0.117505 | 0.000241 | 0.000362 | 0.009048 |
| 3 | 3.081143 | 9683 | 0.799029 | 0.199422 | 0.000000 | 0.001549 | 0.000000 |
| 4 | 3.091216 | 9655 | 0.808389 | 0.190782 | 0.000104 | 0.000725 | 0.000000 |
| 5 | 3.083239 | 9641 | 0.806452 | 0.191059 | 0.000207 | 0.002282 | 0.000000 |
| 6 | -0.699816 | 2068 | 0.000967 | 0.010155 | 0.000000 | 0.000000 | 0.988878 |
| 7 | 8.204656 | 10240 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 8 | 3.081143 | 9683 | 0.799029 | 0.199422 | 0.000000 | 0.001549 | 0.000000 |
