# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `4`
- Scenarios: `1, 2, 3, 4, 5, 6, 7, 8`

## Aggregate

- Mean reward across scenario means: `4.044421`
- Total done count: `67843`
- Success rate per done: `0.965627`
- Collision rate per done: `0.027755`
- Out-of-road rate per done: `0.006441`
- Fall rate per done: `0.000177`
- Timeout rate per done: `0.000000`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.139437 | 8581 | 0.938935 | 0.061065 | 0.000000 | 0.000000 | 0.000000 |
| 2 | 3.282968 | 8734 | 0.941493 | 0.046371 | 0.011793 | 0.000343 | 0.000000 |
| 3 | 3.668072 | 8429 | 0.963697 | 0.026100 | 0.009966 | 0.000237 | 0.000000 |
| 4 | 3.744721 | 8087 | 0.969952 | 0.009521 | 0.020403 | 0.000124 | 0.000000 |
| 5 | 3.587244 | 9199 | 0.951951 | 0.047505 | 0.000109 | 0.000435 | 0.000000 |
| 6 | 3.054596 | 6144 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 7 | 8.210253 | 10240 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 8 | 3.668072 | 8429 | 0.963697 | 0.026100 | 0.009966 | 0.000237 | 0.000000 |
