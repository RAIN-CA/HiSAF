# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-MultiDynamic-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-06_03-29-55_ppo_torch_stageB_multidynamic2_basic_from_final_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Scenarios: `1, 2, 3, 4, 5, 6, 7, 8, 9, 10`

## Aggregate

- Mean reward across scenario means: `0.856410`
- Total done count: `84732`
- Success rate per done: `0.713426`
- Collision rate per done: `0.148751`
- Out-of-road rate per done: `0.104966`
- Fall rate per done: `0.032219`
- Timeout rate per done: `0.000885`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2.408448 | 8839 | 0.601086 | 0.374590 | 0.000000 | 0.020025 | 0.004299 |
| 2 | 2.197406 | 8414 | 0.553482 | 0.321845 | 0.093772 | 0.028405 | 0.002734 |
| 3 | 3.017338 | 8173 | 0.823443 | 0.012847 | 0.136302 | 0.027652 | 0.000000 |
| 4 | 3.349508 | 8829 | 0.906898 | 0.012912 | 0.078944 | 0.001472 | 0.000000 |
| 5 | 2.694579 | 7401 | 0.719227 | 0.017160 | 0.211998 | 0.051615 | 0.000000 |
| 6 | -2.344883 | 9427 | 0.383473 | 0.455182 | 0.069587 | 0.091333 | 0.001485 |
| 7 | -11.709849 | 7659 | 0.733908 | 0.000000 | 0.212169 | 0.053923 | 0.000000 |
| 8 | 3.017338 | 8173 | 0.823443 | 0.012847 | 0.136302 | 0.027652 | 0.000000 |
| 9 | 3.042719 | 8677 | 0.872882 | 0.051055 | 0.068457 | 0.007722 | 0.000000 |
| 10 | 2.891499 | 9140 | 0.752735 | 0.153173 | 0.080525 | 0.013786 | 0.000000 |
