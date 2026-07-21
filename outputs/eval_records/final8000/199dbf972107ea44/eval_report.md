# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-MultiDynamic-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Scenarios: `9, 10`

## Aggregate

- Mean reward across scenario means: `2.673149`
- Total done count: `18612`
- Success rate per done: `0.624221`
- Collision rate per done: `0.354556`
- Out-of-road rate per done: `0.014399`
- Fall rate per done: `0.006662`
- Timeout rate per done: `0.000215`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 9 | 2.821953 | 9099 | 0.715024 | 0.268271 | 0.011540 | 0.005056 | 0.000110 |
| 10 | 2.524344 | 9513 | 0.537370 | 0.437086 | 0.017134 | 0.008199 | 0.000315 |
