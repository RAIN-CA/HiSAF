# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-MultiDynamic-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Scenarios: `9, 10`

## Aggregate

- Mean reward across scenario means: `2.676088`
- Total done count: `18598`
- Success rate per done: `0.624422`
- Collision rate per done: `0.351436`
- Out-of-road rate per done: `0.016776`
- Fall rate per done: `0.007420`
- Timeout rate per done: `0.000000`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 9 | 2.823033 | 9094 | 0.714427 | 0.267649 | 0.011766 | 0.006158 | 0.000000 |
| 10 | 2.529143 | 9504 | 0.538300 | 0.431608 | 0.021570 | 0.008628 | 0.000000 |
