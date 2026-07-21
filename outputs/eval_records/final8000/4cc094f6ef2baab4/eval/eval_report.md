# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-MultiDynamic-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Scenarios: `9, 10`

## Aggregate

- Mean reward across scenario means: `2.569524`
- Total done count: `18370`
- Success rate per done: `0.635656`
- Collision rate per done: `0.357158`
- Out-of-road rate per done: `0.003484`
- Fall rate per done: `0.006913`
- Timeout rate per done: `0.000272`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 9 | 2.766156 | 9036 | 0.722444 | 0.270806 | 0.002656 | 0.006529 | 0.000221 |
| 10 | 2.372892 | 9334 | 0.551639 | 0.440754 | 0.004285 | 0.007285 | 0.000321 |
