# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_configurable`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-11_11-45-07_ppo_torch_ablation_no_velocity_token_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `1`
- Scenarios: `1, 2, 3, 4, 5, 6, 7, 8`

## Aggregate

- Mean reward across scenario means: `3.907880`
- Total done count: `67740`
- Success rate per done: `0.914482`
- Collision rate per done: `0.055506`
- Out-of-road rate per done: `0.021937`
- Fall rate per done: `0.008075`
- Timeout rate per done: `0.000000`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.007300 | 8575 | 0.901574 | 0.098426 | 0.000000 | 0.000000 | 0.000000 |
| 2 | 3.068985 | 9118 | 0.821123 | 0.161878 | 0.011516 | 0.005484 | 0.000000 |
| 3 | 3.507607 | 8403 | 0.924432 | 0.046412 | 0.015590 | 0.013567 | 0.000000 |
| 4 | 3.298553 | 8568 | 0.950630 | 0.049020 | 0.000000 | 0.000350 | 0.000000 |
| 5 | 3.691406 | 8034 | 0.904033 | 0.029873 | 0.033607 | 0.032487 | 0.000000 |
| 6 | 2.981125 | 6399 | 0.866542 | 0.000000 | 0.132677 | 0.000781 | 0.000000 |
| 7 | 8.200458 | 10240 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 8 | 3.507607 | 8403 | 0.924432 | 0.046412 | 0.015590 | 0.013567 | 0.000000 |
