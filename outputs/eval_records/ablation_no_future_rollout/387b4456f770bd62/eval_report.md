# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_configurable`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-12_21-39-05_ppo_torch_ablation_no_future_rollout_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `1`
- Scenarios: `1, 2, 3, 4, 5, 6, 7, 8`

## Aggregate

- Mean reward across scenario means: `4.069131`
- Total done count: `70639`
- Success rate per done: `0.977732`
- Collision rate per done: `0.019550`
- Out-of-road rate per done: `0.000283`
- Fall rate per done: `0.002435`
- Timeout rate per done: `0.000000`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.288451 | 8454 | 0.967589 | 0.032292 | 0.000000 | 0.000118 | 0.000000 |
| 2 | 3.441586 | 8847 | 0.980558 | 0.013677 | 0.000000 | 0.005765 | 0.000000 |
| 3 | 3.596280 | 9247 | 0.967665 | 0.029307 | 0.000541 | 0.002487 | 0.000000 |
| 4 | 3.645424 | 9430 | 0.965960 | 0.029480 | 0.000424 | 0.004136 | 0.000000 |
| 5 | 3.539978 | 9030 | 0.976966 | 0.018494 | 0.000664 | 0.003876 | 0.000000 |
| 6 | 3.231672 | 6144 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 7 | 8.213375 | 10240 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 8 | 3.596280 | 9247 | 0.967665 | 0.029307 | 0.000541 | 0.002487 | 0.000000 |
