# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-DynamicTransfer-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `2`
- Scenarios: `11, 12, 13, 14`

## Aggregate

- Mean reward across scenario means: `3.129740`
- Total done count: `34914`
- Success rate per done: `0.926104`
- Collision rate per done: `0.064129`
- Out-of-road rate per done: `0.006072`
- Fall rate per done: `0.003723`
- Timeout rate per done: `0.000000`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | 2.996975 | 8400 | 0.913095 | 0.072143 | 0.007500 | 0.007262 | 0.000000 |
| 12 | 3.486819 | 9588 | 0.990822 | 0.009178 | 0.000000 | 0.000000 | 0.000000 |
| 13 | 2.977770 | 8437 | 0.870452 | 0.116274 | 0.006993 | 0.006400 | 0.000000 |
| 14 | 3.057395 | 8489 | 0.921192 | 0.066439 | 0.010602 | 0.001767 | 0.000000 |
