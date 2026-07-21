# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-MultiDynamic-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-06_15-44-49_ppo_torch_stageB_mixed_1to8_plus9x2_randgap_basic_from_final_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Scenarios: `9, 10`

## Aggregate

- Mean reward across scenario means: `2.563345`
- Total done count: `18786`
- Success rate per done: `0.617854`
- Collision rate per done: `0.212445`
- Out-of-road rate per done: `0.148941`
- Fall rate per done: `0.021239`
- Timeout rate per done: `0.000053`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 9 | 2.666028 | 9255 | 0.678660 | 0.152458 | 0.149109 | 0.020097 | 0.000000 |
| 10 | 2.460662 | 9531 | 0.558808 | 0.270696 | 0.148778 | 0.022348 | 0.000105 |
