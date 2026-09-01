# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_configurable`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-11_11-45-07_ppo_torch_ablation_no_velocity_token_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `1`
- Scenarios: `1, 2, 3, 4, 5, 6, 7, 8`

## Aggregate

- Mean reward across scenario means: `3.905711`
- Total done count: `67846`
- Success rate per done: `0.912685`
- Collision rate per done: `0.056731`
- Out-of-road rate per done: `0.022183`
- Fall rate per done: `0.008342`
- Timeout rate per done: `0.000059`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.013066 | 8565 | 0.904962 | 0.095038 | 0.000000 | 0.000000 | 0.000000 |
| 2 | 3.062719 | 9173 | 0.810531 | 0.170936 | 0.013627 | 0.004906 | 0.000000 |
| 3 | 3.500137 | 8422 | 0.923415 | 0.045239 | 0.014130 | 0.017098 | 0.000119 |
| 4 | 3.279655 | 8593 | 0.944373 | 0.054696 | 0.000233 | 0.000582 | 0.000116 |
| 5 | 3.699371 | 8031 | 0.909849 | 0.029262 | 0.032873 | 0.027892 | 0.000125 |
| 6 | 2.977231 | 6400 | 0.862500 | 0.000000 | 0.136875 | 0.000625 | 0.000000 |
| 7 | 8.213375 | 10240 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 8 | 3.500137 | 8422 | 0.923415 | 0.045239 | 0.014130 | 0.017098 | 0.000119 |
