# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-MultiDynamic-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-06_03-29-55_ppo_torch_stageB_multidynamic2_basic_from_final_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Scenarios: `1, 2, 3, 4, 5, 6, 7, 8, 9, 10`

## Aggregate

- Mean reward across scenario means: `0.868405`
- Total done count: `84473`
- Success rate per done: `0.716406`
- Collision rate per done: `0.147574`
- Out-of-road rate per done: `0.103986`
- Fall rate per done: `0.031253`
- Timeout rate per done: `0.000983`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2.377204 | 8801 | 0.594819 | 0.375753 | 0.000000 | 0.024202 | 0.005227 |
| 2 | 2.217840 | 8366 | 0.568372 | 0.308272 | 0.097777 | 0.023189 | 0.002630 |
| 3 | 2.991391 | 8100 | 0.819506 | 0.014568 | 0.140000 | 0.026173 | 0.000000 |
| 4 | 3.361697 | 8755 | 0.919360 | 0.013592 | 0.065905 | 0.001142 | 0.000000 |
| 5 | 2.688146 | 7363 | 0.723754 | 0.015754 | 0.209697 | 0.050795 | 0.000000 |
| 6 | -2.241568 | 9429 | 0.394103 | 0.449040 | 0.066603 | 0.089511 | 0.001591 |
| 7 | -11.648028 | 7683 | 0.740336 | 0.000000 | 0.208903 | 0.050761 | 0.000000 |
| 8 | 2.991391 | 8100 | 0.819506 | 0.014568 | 0.140000 | 0.026173 | 0.000000 |
| 9 | 3.052813 | 8686 | 0.874511 | 0.050311 | 0.067350 | 0.007944 | 0.000000 |
| 10 | 2.893162 | 9190 | 0.747878 | 0.156474 | 0.082590 | 0.013275 | 0.000000 |
