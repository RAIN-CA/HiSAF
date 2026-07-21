# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_configurable`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-13_07-25-53_ppo_torch_ablation_no_goal_cross_attn_decoder_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `1`
- Scenarios: `1, 2, 3, 4, 5, 6, 7, 8`

## Aggregate

- Mean reward across scenario means: `3.946770`
- Total done count: `70758`
- Success rate per done: `0.922058`
- Collision rate per done: `0.065406`
- Out-of-road rate per done: `0.007660`
- Fall rate per done: `0.004848`
- Timeout rate per done: `0.000028`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2.943513 | 9404 | 0.751595 | 0.243301 | 0.000106 | 0.004785 | 0.000213 |
| 2 | 3.323183 | 9123 | 0.926998 | 0.071468 | 0.000000 | 0.001535 | 0.000000 |
| 3 | 3.526279 | 8900 | 0.930225 | 0.047303 | 0.014270 | 0.008202 | 0.000000 |
| 4 | 3.580149 | 9383 | 0.953853 | 0.041458 | 0.000000 | 0.004689 | 0.000000 |
| 5 | 3.493800 | 8663 | 0.903382 | 0.052753 | 0.033014 | 0.010851 | 0.000000 |
| 6 | 3.057949 | 6145 | 0.999837 | 0.000000 | 0.000163 | 0.000000 | 0.000000 |
| 7 | 8.123012 | 10240 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 8 | 3.526279 | 8900 | 0.930225 | 0.047303 | 0.014270 | 0.008202 | 0.000000 |
