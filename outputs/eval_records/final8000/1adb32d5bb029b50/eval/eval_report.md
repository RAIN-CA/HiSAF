# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-DynamicTransfer-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `1`
- Scenarios: `11, 12, 13, 14`

## Aggregate

- Mean reward across scenario means: `3.135276`
- Total done count: `35033`
- Success rate per done: `0.924386`
- Collision rate per done: `0.065995`
- Out-of-road rate per done: `0.006166`
- Fall rate per done: `0.003454`
- Timeout rate per done: `0.000000`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | 2.996922 | 8398 | 0.913432 | 0.072874 | 0.005597 | 0.008097 | 0.000000 |
| 12 | 3.491260 | 9654 | 0.984980 | 0.015020 | 0.000000 | 0.000000 | 0.000000 |
| 13 | 2.985650 | 8425 | 0.872404 | 0.114303 | 0.007715 | 0.005579 | 0.000000 |
| 14 | 3.067271 | 8556 | 0.917952 | 0.069191 | 0.012155 | 0.000701 | 0.000000 |
