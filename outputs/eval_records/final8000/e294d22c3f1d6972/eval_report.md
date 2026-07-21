# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-MultiDynamic-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt`
- Num envs: `64`
- Steps per scenario: `300`
- Scenarios: `9`

## Aggregate

- Mean reward across scenario means: `2.640366`
- Total done count: `64`
- Success rate per done: `0.703125`
- Collision rate per done: `0.281250`
- Out-of-road rate per done: `0.015625`
- Fall rate per done: `0.000000`
- Timeout rate per done: `0.000000`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 9 | 2.640366 | 64 | 0.703125 | 0.281250 | 0.015625 | 0.000000 | 0.000000 |
