# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-MultiDynamic-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-06_03-29-55_ppo_torch_stageB_multidynamic2_basic_from_final_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Scenarios: `1, 2, 3, 4, 5, 6, 7, 8, 9, 10`

## Aggregate

- Mean reward across scenario means: `0.868061`
- Total done count: `84542`
- Success rate per done: `0.715124`
- Collision rate per done: `0.150174`
- Out-of-road rate per done: `0.102422`
- Fall rate per done: `0.031535`
- Timeout rate per done: `0.000994`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2.343805 | 8724 | 0.588262 | 0.382623 | 0.000115 | 0.022467 | 0.006648 |
| 2 | 2.202989 | 8383 | 0.556125 | 0.322200 | 0.096624 | 0.023381 | 0.002028 |
| 3 | 3.012321 | 8121 | 0.826376 | 0.014900 | 0.132496 | 0.026351 | 0.000000 |
| 4 | 3.359215 | 8798 | 0.915322 | 0.012389 | 0.071494 | 0.000909 | 0.000000 |
| 5 | 2.690673 | 7357 | 0.725160 | 0.015631 | 0.204975 | 0.054370 | 0.000000 |
| 6 | -2.299894 | 9465 | 0.386476 | 0.457369 | 0.066561 | 0.089593 | 0.000951 |
| 7 | -11.580931 | 7684 | 0.745966 | 0.000000 | 0.199896 | 0.054138 | 0.000000 |
| 8 | 3.012321 | 8121 | 0.826376 | 0.014900 | 0.132496 | 0.026351 | 0.000000 |
| 9 | 3.057591 | 8728 | 0.873167 | 0.051329 | 0.069317 | 0.006531 | 0.000000 |
| 10 | 2.882525 | 9161 | 0.746971 | 0.154350 | 0.086017 | 0.012772 | 0.000000 |
