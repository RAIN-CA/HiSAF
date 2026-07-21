# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-MultiDynamic-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-08_08-03-39_ppo_torch_stageB_mixed_1to8_plus9x4_flexible_anchor_no_offroad_from_final_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Scenarios: `1, 2, 3, 4, 5, 6, 7, 8`

## Aggregate

- Mean reward across scenario means: `0.379449`
- Total done count: `84218`
- Success rate per done: `0.534482`
- Collision rate per done: `0.069201`
- Out-of-road rate per done: `0.379408`
- Fall rate per done: `0.017193`
- Timeout rate per done: `0.000036`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2.841845 | 10456 | 0.579285 | 0.000000 | 0.420715 | 0.000000 | 0.000000 |
| 2 | 2.537363 | 10649 | 0.464645 | 0.174383 | 0.356184 | 0.005447 | 0.000094 |
| 3 | 3.050998 | 10127 | 0.585958 | 0.038511 | 0.371186 | 0.004740 | 0.000000 |
| 4 | 2.864347 | 10355 | 0.599421 | 0.000000 | 0.400579 | 0.000000 | 0.000000 |
| 5 | 3.234563 | 9945 | 0.568929 | 0.075616 | 0.345500 | 0.010659 | 0.000000 |
| 6 | -1.810822 | 12128 | 0.342431 | 0.201105 | 0.358674 | 0.097955 | 0.000165 |
| 7 | -12.733700 | 10431 | 0.586904 | 0.000000 | 0.413096 | 0.000000 | 0.000000 |
| 8 | 3.050998 | 10127 | 0.585958 | 0.038511 | 0.371186 | 0.004740 | 0.000000 |
