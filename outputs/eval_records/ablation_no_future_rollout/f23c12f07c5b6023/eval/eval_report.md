# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_configurable`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-12_21-39-05_ppo_torch_ablation_no_future_rollout_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `1`
- Scenarios: `1, 2, 3, 4, 5, 6, 7, 8`

## Aggregate

- Mean reward across scenario means: `4.070247`
- Total done count: `70735`
- Success rate per done: `0.977493`
- Collision rate per done: `0.020287`
- Out-of-road rate per done: `0.000198`
- Fall rate per done: `0.001965`
- Timeout rate per done: `0.000057`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.288849 | 8482 | 0.964395 | 0.035605 | 0.000000 | 0.000000 | 0.000000 |
| 2 | 3.438828 | 8849 | 0.978077 | 0.016838 | 0.000113 | 0.004972 | 0.000000 |
| 3 | 3.600624 | 9281 | 0.971016 | 0.026398 | 0.000215 | 0.002263 | 0.000108 |
| 4 | 3.643349 | 9415 | 0.963569 | 0.032183 | 0.000531 | 0.003611 | 0.000106 |
| 5 | 3.545684 | 9043 | 0.976225 | 0.021121 | 0.000442 | 0.002101 | 0.000111 |
| 6 | 3.234580 | 6144 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 7 | 8.209435 | 10240 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 8 | 3.600624 | 9281 | 0.971016 | 0.026398 | 0.000215 | 0.002263 | 0.000108 |
