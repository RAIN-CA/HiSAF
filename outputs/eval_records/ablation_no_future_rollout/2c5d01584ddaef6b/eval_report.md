# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-DynamicTransfer-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_configurable`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-12_21-39-05_ppo_torch_ablation_no_future_rollout_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `1`
- Scenarios: `11, 12, 13, 14`

## Aggregate

- Mean reward across scenario means: `3.264036`
- Total done count: `37216`
- Success rate per done: `0.895636`
- Collision rate per done: `0.085931`
- Out-of-road rate per done: `0.004971`
- Fall rate per done: `0.012736`
- Timeout rate per done: `0.000725`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | 2.876208 | 9177 | 0.746649 | 0.198649 | 0.013839 | 0.037921 | 0.002942 |
| 12 | 3.585746 | 9894 | 0.997372 | 0.002628 | 0.000000 | 0.000000 | 0.000000 |
| 13 | 3.176322 | 8957 | 0.864129 | 0.120688 | 0.005359 | 0.009825 | 0.000000 |
| 14 | 3.417871 | 9188 | 0.965607 | 0.029168 | 0.001088 | 0.004136 | 0.000000 |
