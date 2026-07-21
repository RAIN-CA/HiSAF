# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-DynamicTransfer-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_configurable`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-12_10-52-01_ppo_torch_ablation_configurable_full_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `1`
- Scenarios: `11, 12, 13, 14`

## Aggregate

- Mean reward across scenario means: `3.128437`
- Total done count: `34914`
- Success rate per done: `0.925589`
- Collision rate per done: `0.065418`
- Out-of-road rate per done: `0.005786`
- Fall rate per done: `0.003237`
- Timeout rate per done: `0.000029`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | 3.002742 | 8387 | 0.916418 | 0.071897 | 0.004531 | 0.007035 | 0.000119 |
| 12 | 3.478013 | 9593 | 0.986657 | 0.013343 | 0.000000 | 0.000000 | 0.000000 |
| 13 | 2.973019 | 8419 | 0.870768 | 0.115453 | 0.008315 | 0.005701 | 0.000000 |
| 14 | 3.059974 | 8515 | 0.920023 | 0.068233 | 0.011039 | 0.000705 | 0.000000 |
