# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `4`
- Scenarios: `1, 2, 3, 4, 5, 6, 7, 8`

## Aggregate

- Mean reward across scenario means: `4.042375`
- Total done count: `67893`
- Success rate per done: `0.964503`
- Collision rate per done: `0.028663`
- Out-of-road rate per done: `0.006584`
- Fall rate per done: `0.000250`
- Timeout rate per done: `0.000000`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.134114 | 8599 | 0.935574 | 0.064310 | 0.000116 | 0.000000 | 0.000000 |
| 2 | 3.277602 | 8754 | 0.939228 | 0.048092 | 0.012451 | 0.000228 | 0.000000 |
| 3 | 3.663933 | 8433 | 0.960631 | 0.028222 | 0.010672 | 0.000474 | 0.000000 |
| 4 | 3.753411 | 8096 | 0.972332 | 0.008276 | 0.019269 | 0.000124 | 0.000000 |
| 5 | 3.588007 | 9194 | 0.952578 | 0.046661 | 0.000109 | 0.000653 | 0.000000 |
| 6 | 3.050457 | 6144 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 7 | 8.207546 | 10240 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 8 | 3.663933 | 8433 | 0.960631 | 0.028222 | 0.010672 | 0.000474 | 0.000000 |
