# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-MultiDynamic-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Scenarios: `9, 10`

## Aggregate

- Mean reward across scenario means: `2.670463`
- Total done count: `18653`
- Success rate per done: `0.618131`
- Collision rate per done: `0.358655`
- Out-of-road rate per done: `0.016995`
- Fall rate per done: `0.006272`
- Timeout rate per done: `0.000000`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 9 | 2.824842 | 9133 | 0.710719 | 0.273842 | 0.011825 | 0.003723 | 0.000000 |
| 10 | 2.516085 | 9520 | 0.529307 | 0.440021 | 0.021954 | 0.008718 | 0.000000 |
