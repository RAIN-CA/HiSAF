# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `4`
- Scenarios: `1, 2, 3, 4, 5, 6, 7, 8`

## Aggregate

- Mean reward across scenario means: `4.043166`
- Total done count: `67823`
- Success rate per done: `0.965012`
- Collision rate per done: `0.028132`
- Out-of-road rate per done: `0.006620`
- Fall rate per done: `0.000280`
- Timeout rate per done: `0.000000`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.139584 | 8599 | 0.934760 | 0.065240 | 0.000000 | 0.000000 | 0.000000 |
| 2 | 3.287579 | 8734 | 0.942409 | 0.047057 | 0.010305 | 0.000572 | 0.000000 |
| 3 | 3.665081 | 8431 | 0.962163 | 0.026687 | 0.010912 | 0.000237 | 0.000000 |
| 4 | 3.747363 | 8077 | 0.970905 | 0.007305 | 0.021171 | 0.000619 | 0.000000 |
| 5 | 3.584412 | 9167 | 0.952438 | 0.046580 | 0.000436 | 0.000545 | 0.000000 |
| 6 | 3.053905 | 6144 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 7 | 8.202327 | 10240 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 8 | 3.665081 | 8431 | 0.962163 | 0.026687 | 0.010912 | 0.000237 | 0.000000 |
