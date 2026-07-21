# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-DynamicTransfer-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_configurable`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-18_18-43-50_ppo_torch_ablation_no_velocity_token_no_future_rollout_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `1`
- Scenarios: `11, 12, 13, 14`

## Aggregate

- Mean reward across scenario means: `3.010855`
- Total done count: `34717`
- Success rate per done: `0.895181`
- Collision rate per done: `0.100844`
- Out-of-road rate per done: `0.001527`
- Fall rate per done: `0.002420`
- Timeout rate per done: `0.000029`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | 2.908523 | 8030 | 0.965006 | 0.033748 | 0.000498 | 0.000747 | 0.000000 |
| 12 | 3.142654 | 8731 | 0.998855 | 0.001031 | 0.000000 | 0.000115 | 0.000000 |
| 13 | 2.828608 | 8525 | 0.789091 | 0.200587 | 0.004692 | 0.005513 | 0.000117 |
| 14 | 3.163634 | 9431 | 0.835648 | 0.160216 | 0.000954 | 0.003181 | 0.000000 |
