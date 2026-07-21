# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `4`
- Scenarios: `1, 2, 3, 4, 5, 6, 7, 8`

## Aggregate

- Mean reward across scenario means: `4.041835`
- Total done count: `67827`
- Success rate per done: `0.965250`
- Collision rate per done: `0.028101`
- Out-of-road rate per done: `0.006399`
- Fall rate per done: `0.000265`
- Timeout rate per done: `0.000000`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.139764 | 8583 | 0.939881 | 0.060002 | 0.000000 | 0.000117 | 0.000000 |
| 2 | 3.280820 | 8755 | 0.938892 | 0.047744 | 0.013021 | 0.000457 | 0.000000 |
| 3 | 3.661456 | 8420 | 0.962589 | 0.028504 | 0.008670 | 0.000238 | 0.000000 |
| 4 | 3.746322 | 8100 | 0.969136 | 0.009012 | 0.021481 | 0.000370 | 0.000000 |
| 5 | 3.587836 | 9165 | 0.953519 | 0.045827 | 0.000000 | 0.000655 | 0.000000 |
| 6 | 3.051498 | 6144 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 7 | 8.205525 | 10240 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 8 | 3.661456 | 8420 | 0.962589 | 0.028504 | 0.008670 | 0.000238 | 0.000000 |
