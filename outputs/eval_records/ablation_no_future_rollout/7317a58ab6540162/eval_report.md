# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_configurable`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-12_21-39-05_ppo_torch_ablation_no_future_rollout_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `1`
- Scenarios: `1, 2, 3, 4, 5, 6, 7, 8`

## Aggregate

- Mean reward across scenario means: `4.071227`
- Total done count: `70691`
- Success rate per done: `0.978894`
- Collision rate per done: `0.018998`
- Out-of-road rate per done: `0.000170`
- Fall rate per done: `0.001938`
- Timeout rate per done: `0.000000`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.288945 | 8464 | 0.966328 | 0.033436 | 0.000118 | 0.000118 | 0.000000 |
| 2 | 3.446900 | 8877 | 0.982089 | 0.013067 | 0.000113 | 0.004731 | 0.000000 |
| 3 | 3.598033 | 9244 | 0.971441 | 0.025746 | 0.000216 | 0.002596 | 0.000000 |
| 4 | 3.646311 | 9395 | 0.966046 | 0.031293 | 0.000000 | 0.002661 | 0.000000 |
| 5 | 3.553408 | 9083 | 0.977871 | 0.019157 | 0.000661 | 0.002312 | 0.000000 |
| 6 | 3.233527 | 6144 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 7 | 8.204656 | 10240 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 8 | 3.598033 | 9244 | 0.971441 | 0.025746 | 0.000216 | 0.002596 | 0.000000 |
