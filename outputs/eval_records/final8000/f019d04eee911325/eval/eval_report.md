# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `8`
- Scenarios: `1, 2, 3, 4, 5, 6, 7, 8`

## Aggregate

- Mean reward across scenario means: `3.988395`
- Total done count: `67453`
- Success rate per done: `0.960076`
- Collision rate per done: `0.029176`
- Out-of-road rate per done: `0.010022`
- Fall rate per done: `0.000786`
- Timeout rate per done: `0.000000`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.089326 | 8504 | 0.939440 | 0.060560 | 0.000000 | 0.000000 | 0.000000 |
| 2 | 3.240279 | 8687 | 0.938299 | 0.043513 | 0.017843 | 0.000576 | 0.000000 |
| 3 | 3.573961 | 8405 | 0.948959 | 0.032362 | 0.017014 | 0.001785 | 0.000000 |
| 4 | 3.609765 | 7977 | 0.956876 | 0.012536 | 0.028958 | 0.001630 | 0.000000 |
| 5 | 3.557391 | 9091 | 0.951600 | 0.047410 | 0.000440 | 0.000550 | 0.000000 |
| 6 | 3.065775 | 6144 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 7 | 8.196699 | 10240 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 8 | 3.573961 | 8405 | 0.948959 | 0.032362 | 0.017014 | 0.001785 | 0.000000 |
