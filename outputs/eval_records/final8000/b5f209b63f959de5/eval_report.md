# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-DynamicTransfer-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `2`
- Scenarios: `11, 12, 13, 14`

## Aggregate

- Mean reward across scenario means: `3.129428`
- Total done count: `34852`
- Success rate per done: `0.928698`
- Collision rate per done: `0.061833`
- Out-of-road rate per done: `0.005681`
- Fall rate per done: `0.003787`
- Timeout rate per done: `0.000029`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | 2.999314 | 8402 | 0.915139 | 0.071293 | 0.006427 | 0.007022 | 0.000119 |
| 12 | 3.476659 | 9549 | 0.992774 | 0.007121 | 0.000105 | 0.000000 | 0.000000 |
| 13 | 2.984071 | 8405 | 0.877097 | 0.111005 | 0.005473 | 0.006544 | 0.000000 |
| 14 | 3.057669 | 8496 | 0.921139 | 0.065325 | 0.011417 | 0.002119 | 0.000000 |
