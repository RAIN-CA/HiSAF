# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-MultiDynamic-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-08_08-03-39_ppo_torch_stageB_mixed_1to8_plus9x4_flexible_anchor_no_offroad_from_final_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Scenarios: `1, 2, 3, 4, 5, 6, 7, 8`

## Aggregate

- Mean reward across scenario means: `0.380295`
- Total done count: `84278`
- Success rate per done: `0.533781`
- Collision rate per done: `0.069496`
- Out-of-road rate per done: `0.380704`
- Fall rate per done: `0.016268`
- Timeout rate per done: `0.000083`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2.839450 | 10488 | 0.576087 | 0.000000 | 0.423913 | 0.000000 | 0.000000 |
| 2 | 2.555399 | 10637 | 0.473066 | 0.171383 | 0.348595 | 0.007051 | 0.000376 |
| 3 | 3.043040 | 10143 | 0.580400 | 0.038056 | 0.377797 | 0.004239 | 0.000000 |
| 4 | 2.864909 | 10335 | 0.599903 | 0.000000 | 0.400097 | 0.000000 | 0.000000 |
| 5 | 3.250207 | 9974 | 0.571586 | 0.077602 | 0.343192 | 0.008422 | 0.000100 |
| 6 | -1.805634 | 12079 | 0.346552 | 0.205977 | 0.354417 | 0.093220 | 0.000166 |
| 7 | -12.748048 | 10479 | 0.577441 | 0.000000 | 0.422559 | 0.000000 | 0.000000 |
| 8 | 3.043040 | 10143 | 0.580400 | 0.038056 | 0.377797 | 0.004239 | 0.000000 |
