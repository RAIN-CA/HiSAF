# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-DynamicTransfer-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_configurable`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-12_21-39-05_ppo_torch_ablation_no_future_rollout_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `1`
- Scenarios: `11, 12, 13, 14`

## Aggregate

- Mean reward across scenario means: `3.261061`
- Total done count: `37153`
- Success rate per done: `0.894948`
- Collision rate per done: `0.086776`
- Out-of-road rate per done: `0.005841`
- Fall rate per done: `0.011681`
- Timeout rate per done: `0.000754`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | 2.877980 | 9156 | 0.747706 | 0.200197 | 0.016710 | 0.032547 | 0.002840 |
| 12 | 3.581183 | 9879 | 0.996558 | 0.003239 | 0.000000 | 0.000000 | 0.000202 |
| 13 | 3.173936 | 8955 | 0.863205 | 0.121496 | 0.006253 | 0.009045 | 0.000000 |
| 14 | 3.411146 | 9163 | 0.963549 | 0.029575 | 0.000873 | 0.006002 | 0.000000 |
