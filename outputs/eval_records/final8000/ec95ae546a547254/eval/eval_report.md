# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `1`
- Scenarios: `1, 2, 3, 4, 5, 6, 7, 8`

## Aggregate

- Mean reward across scenario means: `4.071212`
- Total done count: `68158`
- Success rate per done: `0.965345`
- Collision rate per done: `0.027862`
- Out-of-road rate per done: `0.006500`
- Fall rate per done: `0.000293`
- Timeout rate per done: `0.000000`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.165901 | 8652 | 0.933195 | 0.066805 | 0.000000 | 0.000000 | 0.000000 |
| 2 | 3.331062 | 8824 | 0.949343 | 0.045218 | 0.004986 | 0.000453 | 0.000000 |
| 3 | 3.695565 | 8451 | 0.960360 | 0.026387 | 0.012780 | 0.000473 | 0.000000 |
| 4 | 3.801102 | 8169 | 0.964867 | 0.012853 | 0.022157 | 0.000122 | 0.000000 |
| 5 | 3.605327 | 9227 | 0.958817 | 0.040208 | 0.000217 | 0.000759 | 0.000000 |
| 6 | 3.065594 | 6144 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 7 | 8.209580 | 10240 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 8 | 3.695565 | 8451 | 0.960360 | 0.026387 | 0.012780 | 0.000473 | 0.000000 |
