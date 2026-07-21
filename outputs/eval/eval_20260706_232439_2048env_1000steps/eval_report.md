# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-MultiDynamic-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-06_15-44-49_ppo_torch_stageB_mixed_1to8_plus9x2_randgap_basic_from_final_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Scenarios: `9, 10`

## Aggregate

- Mean reward across scenario means: `2.564387`
- Total done count: `18769`
- Success rate per done: `0.620598`
- Collision rate per done: `0.209175`
- Out-of-road rate per done: `0.148223`
- Fall rate per done: `0.022164`
- Timeout rate per done: `0.000000`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 9 | 2.659602 | 9260 | 0.676350 | 0.151404 | 0.153132 | 0.019114 | 0.000000 |
| 10 | 2.469172 | 9509 | 0.566306 | 0.265433 | 0.143443 | 0.025134 | 0.000000 |
