# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `2`
- Scenarios: `1, 2, 3, 4, 5, 6, 7, 8`

## Aggregate

- Mean reward across scenario means: `4.065751`
- Total done count: `68035`
- Success rate per done: `0.965929`
- Collision rate per done: `0.027456`
- Out-of-road rate per done: `0.006364`
- Fall rate per done: `0.000250`
- Timeout rate per done: `0.000000`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.158040 | 8632 | 0.937558 | 0.062442 | 0.000000 | 0.000000 | 0.000000 |
| 2 | 3.315707 | 8789 | 0.945159 | 0.045625 | 0.008989 | 0.000228 | 0.000000 |
| 3 | 3.688076 | 8434 | 0.964430 | 0.025255 | 0.010078 | 0.000237 | 0.000000 |
| 4 | 3.784152 | 8136 | 0.967675 | 0.009956 | 0.022370 | 0.000000 | 0.000000 |
| 5 | 3.591577 | 9226 | 0.952959 | 0.045632 | 0.000217 | 0.001192 | 0.000000 |
| 6 | 3.095288 | 6144 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 7 | 8.205092 | 10240 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 8 | 3.688076 | 8434 | 0.964430 | 0.025255 | 0.010078 | 0.000237 | 0.000000 |
