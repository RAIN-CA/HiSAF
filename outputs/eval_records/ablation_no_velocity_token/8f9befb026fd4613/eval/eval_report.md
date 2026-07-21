# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-DynamicTransfer-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_configurable`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-11_11-45-07_ppo_torch_ablation_no_velocity_token_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `1`
- Scenarios: `11, 12, 13, 14`

## Aggregate

- Mean reward across scenario means: `3.089701`
- Total done count: `34177`
- Success rate per done: `0.912719`
- Collision rate per done: `0.067736`
- Out-of-road rate per done: `0.011177`
- Fall rate per done: `0.008339`
- Timeout rate per done: `0.000029`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | 3.162310 | 8671 | 0.925845 | 0.068504 | 0.000000 | 0.005651 | 0.000000 |
| 12 | 3.129609 | 8798 | 0.903728 | 0.064219 | 0.027165 | 0.004887 | 0.000000 |
| 13 | 2.932101 | 8336 | 0.872241 | 0.115043 | 0.001919 | 0.010677 | 0.000120 |
| 14 | 3.134786 | 8372 | 0.948877 | 0.023531 | 0.015170 | 0.012422 | 0.000000 |
