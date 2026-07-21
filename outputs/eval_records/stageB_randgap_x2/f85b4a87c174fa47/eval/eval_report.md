# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-MultiDynamic-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-06_15-44-49_ppo_torch_stageB_mixed_1to8_plus9x2_randgap_basic_from_final_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Scenarios: `1, 2, 3, 4, 5, 6, 7, 8, 9, 10`

## Aggregate

- Mean reward across scenario means: `1.709392`
- Total done count: `88721`
- Success rate per done: `0.796970`
- Collision rate per done: `0.112600`
- Out-of-road rate per done: `0.071933`
- Fall rate per done: `0.018293`
- Timeout rate per done: `0.000372`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.215348 | 8503 | 0.956368 | 0.000000 | 0.043632 | 0.000000 | 0.000000 |
| 2 | 2.350288 | 8380 | 0.660143 | 0.323031 | 0.003938 | 0.009308 | 0.003819 |
| 3 | 3.190727 | 8944 | 0.854428 | 0.054114 | 0.080277 | 0.011292 | 0.000000 |
| 4 | 3.317444 | 8195 | 0.999634 | 0.000366 | 0.000000 | 0.000000 | 0.000000 |
| 5 | 2.995874 | 9212 | 0.705167 | 0.107360 | 0.160009 | 0.027573 | 0.000000 |
| 6 | -0.058071 | 9593 | 0.748254 | 0.152194 | 0.030856 | 0.068800 | 0.000104 |
| 7 | -6.244361 | 8192 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 8 | 3.190727 | 8944 | 0.854428 | 0.054114 | 0.080277 | 0.011292 | 0.000000 |
| 9 | 2.667762 | 9274 | 0.680397 | 0.150097 | 0.150528 | 0.019409 | 0.000000 |
| 10 | 2.468181 | 9484 | 0.568536 | 0.260544 | 0.145086 | 0.026255 | 0.000000 |
