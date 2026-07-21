# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `8`
- Scenarios: `1, 2, 3, 4, 5, 6, 7, 8`

## Aggregate

- Mean reward across scenario means: `3.986038`
- Total done count: `67375`
- Success rate per done: `0.959673`
- Collision rate per done: `0.029848`
- Out-of-road rate per done: `0.009811`
- Fall rate per done: `0.000623`
- Timeout rate per done: `0.000045`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.079623 | 8494 | 0.939487 | 0.060278 | 0.000000 | 0.000235 | 0.000000 |
| 2 | 3.237563 | 8678 | 0.935123 | 0.044941 | 0.019475 | 0.000461 | 0.000000 |
| 3 | 3.565507 | 8378 | 0.950943 | 0.032108 | 0.015756 | 0.001074 | 0.000119 |
| 4 | 3.609595 | 7972 | 0.955093 | 0.015304 | 0.028349 | 0.001129 | 0.000125 |
| 5 | 3.553594 | 9091 | 0.949401 | 0.049390 | 0.000220 | 0.000990 | 0.000000 |
| 6 | 3.062946 | 6144 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 7 | 8.213967 | 10240 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 8 | 3.565507 | 8378 | 0.950943 | 0.032108 | 0.015756 | 0.001074 | 0.000119 |
