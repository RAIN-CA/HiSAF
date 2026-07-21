# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_configurable`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-12_21-39-05_ppo_torch_ablation_no_future_rollout_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `1`
- Scenarios: `1, 2, 3, 4, 5, 6, 7, 8`

## Aggregate

- Mean reward across scenario means: `4.069174`
- Total done count: `70597`
- Success rate per done: `0.978696`
- Collision rate per done: `0.018754`
- Out-of-road rate per done: `0.000283`
- Fall rate per done: `0.002252`
- Timeout rate per done: `0.000014`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.287900 | 8471 | 0.964939 | 0.035061 | 0.000000 | 0.000000 | 0.000000 |
| 2 | 3.440752 | 8823 | 0.980959 | 0.014054 | 0.000000 | 0.004987 | 0.000000 |
| 3 | 3.593948 | 9220 | 0.972017 | 0.023753 | 0.000542 | 0.003688 | 0.000000 |
| 4 | 3.649192 | 9441 | 0.965258 | 0.031882 | 0.000424 | 0.002436 | 0.000000 |
| 5 | 3.543941 | 9038 | 0.978424 | 0.018146 | 0.000664 | 0.002655 | 0.000111 |
| 6 | 3.234128 | 6144 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 7 | 8.209580 | 10240 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 8 | 3.593948 | 9220 | 0.972017 | 0.023753 | 0.000542 | 0.003688 | 0.000000 |
