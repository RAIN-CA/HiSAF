# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `2`
- Scenarios: `1, 2, 3, 4, 5, 6, 7, 8`

## Aggregate

- Mean reward across scenario means: `4.063217`
- Total done count: `68022`
- Success rate per done: `0.965394`
- Collision rate per done: `0.028197`
- Out-of-road rate per done: `0.006072`
- Fall rate per done: `0.000353`
- Timeout rate per done: `0.000000`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.160876 | 8641 | 0.936234 | 0.063766 | 0.000000 | 0.000000 | 0.000000 |
| 2 | 3.306061 | 8786 | 0.941384 | 0.048714 | 0.009788 | 0.000228 | 0.000000 |
| 3 | 3.674544 | 8435 | 0.961589 | 0.027860 | 0.009603 | 0.000948 | 0.000000 |
| 4 | 3.780067 | 8128 | 0.970842 | 0.008858 | 0.020300 | 0.000000 | 0.000000 |
| 5 | 3.606506 | 9213 | 0.956257 | 0.043091 | 0.000000 | 0.000651 | 0.000000 |
| 6 | 3.099172 | 6144 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 7 | 8.203965 | 10240 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 8 | 3.674544 | 8435 | 0.961589 | 0.027860 | 0.009603 | 0.000948 | 0.000000 |
