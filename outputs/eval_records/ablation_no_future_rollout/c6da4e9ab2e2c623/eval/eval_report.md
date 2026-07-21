# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-DynamicTransfer-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_configurable`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-12_21-39-05_ppo_torch_ablation_no_future_rollout_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `1`
- Scenarios: `11, 12, 13, 14`

## Aggregate

- Mean reward across scenario means: `3.263731`
- Total done count: `37231`
- Success rate per done: `0.894470`
- Collision rate per done: `0.087400`
- Out-of-road rate per done: `0.004888`
- Fall rate per done: `0.012382`
- Timeout rate per done: `0.000913`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | 2.869573 | 9127 | 0.747124 | 0.199518 | 0.013915 | 0.035828 | 0.003616 |
| 12 | 3.591158 | 9899 | 0.996666 | 0.003233 | 0.000000 | 0.000000 | 0.000101 |
| 13 | 3.182488 | 9002 | 0.862364 | 0.123084 | 0.004666 | 0.009998 | 0.000000 |
| 14 | 3.411707 | 9203 | 0.962078 | 0.031837 | 0.001413 | 0.004781 | 0.000000 |
