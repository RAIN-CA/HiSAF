# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-DynamicTransfer-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_configurable`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-12_21-39-05_ppo_torch_ablation_no_future_rollout_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `1`
- Scenarios: `11, 12, 13, 14`

## Aggregate

- Mean reward across scenario means: `3.263219`
- Total done count: `37291`
- Success rate per done: `0.892601`
- Collision rate per done: `0.090183`
- Out-of-road rate per done: `0.004746`
- Fall rate per done: `0.011692`
- Timeout rate per done: `0.000778`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | 2.882016 | 9197 | 0.747091 | 0.204958 | 0.012178 | 0.032728 | 0.003044 |
| 12 | 3.581600 | 9871 | 0.996859 | 0.003039 | 0.000000 | 0.000000 | 0.000101 |
| 13 | 3.177538 | 9004 | 0.859507 | 0.125500 | 0.006108 | 0.008885 | 0.000000 |
| 14 | 3.411721 | 9219 | 0.958455 | 0.034494 | 0.001085 | 0.005966 | 0.000000 |
