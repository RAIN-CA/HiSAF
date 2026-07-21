# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-MultiDynamic-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-06_03-29-55_ppo_torch_stageB_multidynamic2_basic_from_final_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Scenarios: `1, 2, 3, 4, 5, 6, 7, 8, 9, 10`

## Aggregate

- Mean reward across scenario means: `0.853774`
- Total done count: `84394`
- Success rate per done: `0.714826`
- Collision rate per done: `0.149371`
- Out-of-road rate per done: `0.102353`
- Fall rate per done: `0.032562`
- Timeout rate per done: `0.001031`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2.353337 | 8703 | 0.596001 | 0.374928 | 0.000000 | 0.023210 | 0.005860 |
| 2 | 2.184790 | 8376 | 0.548472 | 0.323543 | 0.098615 | 0.027698 | 0.001791 |
| 3 | 3.028030 | 8164 | 0.826556 | 0.015924 | 0.130573 | 0.027070 | 0.000000 |
| 4 | 3.353318 | 8789 | 0.914439 | 0.013085 | 0.071453 | 0.001138 | 0.000000 |
| 5 | 2.666864 | 7366 | 0.715042 | 0.017649 | 0.207575 | 0.059734 | 0.000000 |
| 6 | -2.276879 | 9426 | 0.389985 | 0.453851 | 0.069170 | 0.085720 | 0.002122 |
| 7 | -11.746208 | 7595 | 0.738512 | 0.000000 | 0.205530 | 0.055958 | 0.000000 |
| 8 | 3.028030 | 8164 | 0.826556 | 0.015924 | 0.130573 | 0.027070 | 0.000000 |
| 9 | 3.055882 | 8682 | 0.875720 | 0.049067 | 0.067957 | 0.007141 | 0.000115 |
| 10 | 2.890573 | 9129 | 0.751232 | 0.155986 | 0.078870 | 0.013912 | 0.000000 |
