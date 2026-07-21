# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-MultiDynamic-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-06_15-44-49_ppo_torch_stageB_mixed_1to8_plus9x2_randgap_basic_from_final_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Scenarios: `1, 2, 3, 4, 5, 6, 7, 8, 9, 10`

## Aggregate

- Mean reward across scenario means: `1.704822`
- Total done count: `88814`
- Success rate per done: `0.794627`
- Collision rate per done: `0.114318`
- Out-of-road rate per done: `0.073153`
- Fall rate per done: `0.017666`
- Timeout rate per done: `0.000360`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.213615 | 8550 | 0.953099 | 0.000000 | 0.046901 | 0.000000 | 0.000000 |
| 2 | 2.334072 | 8322 | 0.661379 | 0.322278 | 0.005768 | 0.006849 | 0.003725 |
| 3 | 3.190570 | 8954 | 0.853138 | 0.054166 | 0.079964 | 0.012955 | 0.000000 |
| 4 | 3.317888 | 8194 | 0.999756 | 0.000244 | 0.000000 | 0.000000 | 0.000000 |
| 5 | 2.981072 | 9262 | 0.692291 | 0.114662 | 0.165731 | 0.027640 | 0.000000 |
| 6 | -0.061468 | 9617 | 0.748570 | 0.157118 | 0.031091 | 0.063221 | 0.000104 |
| 7 | -6.246876 | 8192 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 8 | 3.190570 | 8954 | 0.853138 | 0.054166 | 0.079964 | 0.012955 | 0.000000 |
| 9 | 2.659602 | 9260 | 0.676350 | 0.151404 | 0.153132 | 0.019114 | 0.000000 |
| 10 | 2.469172 | 9509 | 0.566306 | 0.265433 | 0.143443 | 0.025134 | 0.000000 |
