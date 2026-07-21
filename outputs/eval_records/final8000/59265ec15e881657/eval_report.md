# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `1`
- Scenarios: `1, 2, 3, 4, 5, 6, 7, 8`

## Aggregate

- Mean reward across scenario means: `4.065914`
- Total done count: `68148`
- Success rate per done: `0.965091`
- Collision rate per done: `0.028453`
- Out-of-road rate per done: `0.006134`
- Fall rate per done: `0.000323`
- Timeout rate per done: `0.000000`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.165959 | 8659 | 0.933826 | 0.066174 | 0.000000 | 0.000000 | 0.000000 |
| 2 | 3.334114 | 8818 | 0.950329 | 0.044228 | 0.004990 | 0.000454 | 0.000000 |
| 3 | 3.688911 | 8449 | 0.960469 | 0.028169 | 0.010889 | 0.000473 | 0.000000 |
| 4 | 3.784848 | 8151 | 0.965403 | 0.011042 | 0.023310 | 0.000245 | 0.000000 |
| 5 | 3.598064 | 9238 | 0.954752 | 0.044382 | 0.000000 | 0.000866 | 0.000000 |
| 6 | 3.066043 | 6144 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 7 | 8.200458 | 10240 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 8 | 3.688911 | 8449 | 0.960469 | 0.028169 | 0.010889 | 0.000473 | 0.000000 |
