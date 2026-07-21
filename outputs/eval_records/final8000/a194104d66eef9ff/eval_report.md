# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-MultiDynamic-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Scenarios: `9, 10`

## Aggregate

- Mean reward across scenario means: `2.590780`
- Total done count: `18407`
- Success rate per done: `0.638507`
- Collision rate per done: `0.353290`
- Out-of-road rate per done: `0.004238`
- Fall rate per done: `0.007986`
- Timeout rate per done: `0.000217`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 9 | 2.779607 | 9015 | 0.732890 | 0.261675 | 0.002551 | 0.005435 | 0.000000 |
| 10 | 2.401953 | 9392 | 0.547913 | 0.441227 | 0.005856 | 0.010434 | 0.000426 |
