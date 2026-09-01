# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-DynamicTransfer-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_configurable`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-12_21-39-05_ppo_torch_ablation_no_future_rollout_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `1`
- Scenarios: `11, 12, 13, 14`

## Aggregate

- Mean reward across scenario means: `3.267438`
- Total done count: `37224`
- Success rate per done: `0.895498`
- Collision rate per done: `0.085697`
- Out-of-road rate per done: `0.005104`
- Fall rate per done: `0.013110`
- Timeout rate per done: `0.000591`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | 2.903432 | 9185 | 0.755471 | 0.191399 | 0.012303 | 0.038650 | 0.002177 |
| 12 | 3.580569 | 9871 | 0.996049 | 0.003748 | 0.000000 | 0.000000 | 0.000203 |
| 13 | 3.167777 | 8973 | 0.857350 | 0.125153 | 0.007355 | 0.010142 | 0.000000 |
| 14 | 3.417975 | 9195 | 0.964655 | 0.029581 | 0.001196 | 0.004568 | 0.000000 |
