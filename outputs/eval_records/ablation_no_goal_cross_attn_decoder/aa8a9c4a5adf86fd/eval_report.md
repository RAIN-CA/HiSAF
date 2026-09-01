# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_configurable`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-13_07-25-53_ppo_torch_ablation_no_goal_cross_attn_decoder_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `1`
- Scenarios: `1, 2, 3, 4, 5, 6, 7, 8`

## Aggregate

- Mean reward across scenario means: `3.940611`
- Total done count: `70806`
- Success rate per done: `0.921052`
- Collision rate per done: `0.065220`
- Out-of-road rate per done: `0.008869`
- Fall rate per done: `0.004858`
- Timeout rate per done: `0.000000`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2.938318 | 9409 | 0.750877 | 0.245722 | 0.000106 | 0.003295 | 0.000000 |
| 2 | 3.329768 | 9101 | 0.932645 | 0.066147 | 0.000000 | 0.001209 | 0.000000 |
| 3 | 3.514118 | 8936 | 0.925806 | 0.048232 | 0.017346 | 0.008617 | 0.000000 |
| 4 | 3.560342 | 9382 | 0.952356 | 0.043168 | 0.000107 | 0.004370 | 0.000000 |
| 5 | 3.489080 | 8658 | 0.900670 | 0.050474 | 0.036498 | 0.012359 | 0.000000 |
| 6 | 3.055765 | 6144 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 7 | 8.123382 | 10240 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 8 | 3.514118 | 8936 | 0.925806 | 0.048232 | 0.017346 | 0.008617 | 0.000000 |
