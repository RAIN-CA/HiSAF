# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_configurable`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-13_07-25-53_ppo_torch_ablation_no_goal_cross_attn_decoder_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `1`
- Scenarios: `1, 2, 3, 4, 5, 6, 7, 8`

## Aggregate

- Mean reward across scenario means: `3.945808`
- Total done count: `70832`
- Success rate per done: `0.922351`
- Collision rate per done: `0.063432`
- Out-of-road rate per done: `0.008753`
- Fall rate per done: `0.005435`
- Timeout rate per done: `0.000028`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2.961633 | 9373 | 0.764110 | 0.229169 | 0.000000 | 0.006508 | 0.000213 |
| 2 | 3.326462 | 9102 | 0.930345 | 0.068227 | 0.000000 | 0.001428 | 0.000000 |
| 3 | 3.522894 | 8966 | 0.925496 | 0.049520 | 0.016395 | 0.008588 | 0.000000 |
| 4 | 3.570340 | 9396 | 0.954023 | 0.041826 | 0.000000 | 0.004151 | 0.000000 |
| 5 | 3.484983 | 8645 | 0.897397 | 0.051243 | 0.037710 | 0.013650 | 0.000000 |
| 6 | 3.056570 | 6144 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 7 | 8.120693 | 10240 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 8 | 3.522894 | 8966 | 0.925496 | 0.049520 | 0.016395 | 0.008588 | 0.000000 |
