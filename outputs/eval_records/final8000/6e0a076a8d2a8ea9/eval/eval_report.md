# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-DynamicTransfer-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `1`
- Scenarios: `11, 12, 13, 14`

## Aggregate

- Mean reward across scenario means: `3.131100`
- Total done count: `34887`
- Success rate per done: `0.927280`
- Collision rate per done: `0.063691`
- Out-of-road rate per done: `0.005905`
- Fall rate per done: `0.003124`
- Timeout rate per done: `0.000000`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | 3.001043 | 8373 | 0.918548 | 0.070584 | 0.003464 | 0.007405 | 0.000000 |
| 12 | 3.478317 | 9576 | 0.988304 | 0.011696 | 0.000000 | 0.000000 | 0.000000 |
| 13 | 2.982732 | 8417 | 0.875252 | 0.111441 | 0.008198 | 0.005109 | 0.000000 |
| 14 | 3.062310 | 8521 | 0.918672 | 0.068184 | 0.012675 | 0.000469 | 0.000000 |
