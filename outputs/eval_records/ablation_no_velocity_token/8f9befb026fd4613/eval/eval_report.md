# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-DynamicTransfer-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_configurable`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-11_11-45-07_ppo_torch_ablation_no_velocity_token_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `1`
- Scenarios: `11, 12, 13, 14`

## Aggregate

- Mean reward across scenario means: `3.094972`
- Total done count: `34111`
- Success rate per done: `0.917065`
- Collision rate per done: `0.064114`
- Out-of-road rate per done: `0.010319`
- Fall rate per done: `0.008443`
- Timeout rate per done: `0.000059`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | 3.160590 | 8630 | 0.930707 | 0.063499 | 0.000000 | 0.005678 | 0.000116 |
| 12 | 3.139482 | 8770 | 0.909806 | 0.057697 | 0.026454 | 0.005929 | 0.000114 |
| 13 | 2.940811 | 8351 | 0.874027 | 0.112202 | 0.002874 | 0.010897 | 0.000000 |
| 14 | 3.139005 | 8360 | 0.953589 | 0.023445 | 0.011483 | 0.011483 | 0.000000 |
