# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-MultiDynamic-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Scenarios: `9, 10`

## Aggregate

- Mean reward across scenario means: `2.579943`
- Total done count: `18297`
- Success rate per done: `0.638411`
- Collision rate per done: `0.354320`
- Out-of-road rate per done: `0.003061`
- Fall rate per done: `0.006996`
- Timeout rate per done: `0.000328`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 9 | 2.755657 | 9000 | 0.720333 | 0.274333 | 0.002444 | 0.004889 | 0.000444 |
| 10 | 2.404229 | 9297 | 0.559105 | 0.431752 | 0.003657 | 0.009035 | 0.000215 |
