# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-MultiDynamic-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-06_15-44-49_ppo_torch_stageB_mixed_1to8_plus9x2_randgap_basic_from_final_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Scenarios: `9, 10`

## Aggregate

- Mean reward across scenario means: `2.567971`
- Total done count: `18758`
- Success rate per done: `0.623840`
- Collision rate per done: `0.205939`
- Out-of-road rate per done: `0.147777`
- Fall rate per done: `0.022870`
- Timeout rate per done: `0.000000`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 9 | 2.667762 | 9274 | 0.680397 | 0.150097 | 0.150528 | 0.019409 | 0.000000 |
| 10 | 2.468181 | 9484 | 0.568536 | 0.260544 | 0.145086 | 0.026255 | 0.000000 |
