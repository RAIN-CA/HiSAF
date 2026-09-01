# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-DynamicTransfer-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_configurable`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-18_18-43-50_ppo_torch_ablation_no_velocity_token_no_future_rollout_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `1`
- Scenarios: `11, 12, 13, 14`

## Aggregate

- Mean reward across scenario means: `3.007216`
- Total done count: `34654`
- Success rate per done: `0.895770`
- Collision rate per done: `0.100277`
- Out-of-road rate per done: `0.001270`
- Fall rate per done: `0.002684`
- Timeout rate per done: `0.000000`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | 2.913127 | 8035 | 0.967268 | 0.030865 | 0.000622 | 0.001245 | 0.000000 |
| 12 | 3.148148 | 8748 | 0.999543 | 0.000457 | 0.000000 | 0.000000 | 0.000000 |
| 13 | 2.814299 | 8483 | 0.786161 | 0.204762 | 0.003419 | 0.005658 | 0.000000 |
| 14 | 3.153291 | 9388 | 0.836919 | 0.158287 | 0.001065 | 0.003728 | 0.000000 |
