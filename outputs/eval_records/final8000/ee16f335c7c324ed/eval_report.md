# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-MultiDynamic-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Scenarios: `9, 10`

## Aggregate

- Mean reward across scenario means: `2.566444`
- Total done count: `18452`
- Success rate per done: `0.629254`
- Collision rate per done: `0.363158`
- Out-of-road rate per done: `0.004498`
- Fall rate per done: `0.007208`
- Timeout rate per done: `0.000379`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 9 | 2.753335 | 9065 | 0.718809 | 0.275896 | 0.002758 | 0.004854 | 0.000441 |
| 10 | 2.379553 | 9387 | 0.542772 | 0.447427 | 0.006179 | 0.009481 | 0.000320 |
