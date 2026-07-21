# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-MultiDynamic-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Scenarios: `9, 10`

## Aggregate

- Mean reward across scenario means: `2.597841`
- Total done count: `18392`
- Success rate per done: `0.636581`
- Collision rate per done: `0.355209`
- Out-of-road rate per done: `0.003480`
- Fall rate per done: `0.007775`
- Timeout rate per done: `0.000435`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 9 | 2.763661 | 9030 | 0.721152 | 0.273643 | 0.002326 | 0.004873 | 0.000332 |
| 10 | 2.432020 | 9362 | 0.555010 | 0.433882 | 0.004593 | 0.010575 | 0.000534 |
