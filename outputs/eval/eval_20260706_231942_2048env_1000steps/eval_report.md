# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-MultiDynamic-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Scenarios: `9, 10`

## Aggregate

- Mean reward across scenario means: `2.673656`
- Total done count: `18551`
- Success rate per done: `0.625303`
- Collision rate per done: `0.352649`
- Out-of-road rate per done: `0.015471`
- Fall rate per done: `0.006576`
- Timeout rate per done: `0.000162`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 9 | 2.818849 | 9097 | 0.714301 | 0.269759 | 0.011212 | 0.004727 | 0.000220 |
| 10 | 2.528463 | 9454 | 0.539666 | 0.432410 | 0.019568 | 0.008356 | 0.000106 |
