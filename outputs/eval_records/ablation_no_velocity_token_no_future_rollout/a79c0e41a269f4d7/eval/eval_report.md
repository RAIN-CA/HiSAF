# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-DynamicTransfer-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_configurable`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-18_18-43-50_ppo_torch_ablation_no_velocity_token_no_future_rollout_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `1`
- Scenarios: `11, 12, 13, 14`

## Aggregate

- Mean reward across scenario means: `3.017195`
- Total done count: `34728`
- Success rate per done: `0.896280`
- Collision rate per done: `0.100438`
- Out-of-road rate per done: `0.001296`
- Fall rate per done: `0.001987`
- Timeout rate per done: `0.000000`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | 2.903108 | 8011 | 0.964798 | 0.033204 | 0.000749 | 0.001248 | 0.000000 |
| 12 | 3.144236 | 8736 | 0.999199 | 0.000801 | 0.000000 | 0.000000 | 0.000000 |
| 13 | 2.847189 | 8576 | 0.785564 | 0.206157 | 0.003731 | 0.004548 | 0.000000 |
| 14 | 3.174248 | 9405 | 0.843275 | 0.153854 | 0.000744 | 0.002127 | 0.000000 |
