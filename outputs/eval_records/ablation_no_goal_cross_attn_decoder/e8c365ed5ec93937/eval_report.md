# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_configurable`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-13_07-25-53_ppo_torch_ablation_no_goal_cross_attn_decoder_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `1`
- Scenarios: `1, 2, 3, 4, 5, 6, 7, 8`

## Aggregate

- Mean reward across scenario means: `3.946813`
- Total done count: `70734`
- Success rate per done: `0.922244`
- Collision rate per done: `0.065047`
- Out-of-road rate per done: `0.007959`
- Fall rate per done: `0.004736`
- Timeout rate per done: `0.000014`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2.942529 | 9398 | 0.753245 | 0.243137 | 0.000000 | 0.003511 | 0.000106 |
| 2 | 3.324689 | 9088 | 0.931778 | 0.066681 | 0.000000 | 0.001540 | 0.000000 |
| 3 | 3.529964 | 8905 | 0.928243 | 0.049074 | 0.014374 | 0.008310 | 0.000000 |
| 4 | 3.566935 | 9400 | 0.953617 | 0.041915 | 0.000000 | 0.004468 | 0.000000 |
| 5 | 3.495423 | 8654 | 0.902126 | 0.051075 | 0.035475 | 0.011324 | 0.000000 |
| 6 | 3.056104 | 6144 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 7 | 8.128895 | 10240 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 8 | 3.529964 | 8905 | 0.928243 | 0.049074 | 0.014374 | 0.008310 | 0.000000 |
