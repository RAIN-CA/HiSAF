# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-MultiDynamic-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-08_08-03-39_ppo_torch_stageB_mixed_1to8_plus9x4_flexible_anchor_no_offroad_from_final_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Scenarios: `9, 10`

## Aggregate

- Mean reward across scenario means: `1.525260`
- Total done count: `16777`
- Success rate per done: `0.810038`
- Collision rate per done: `0.161471`
- Out-of-road rate per done: `0.045002`
- Fall rate per done: `0.028432`
- Timeout rate per done: `0.000060`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 9 | 1.582889 | 8328 | 0.860711 | 0.115754 | 0.042988 | 0.023415 | 0.000120 |
| 10 | 1.467631 | 8449 | 0.760090 | 0.206533 | 0.046988 | 0.033377 | 0.000000 |
