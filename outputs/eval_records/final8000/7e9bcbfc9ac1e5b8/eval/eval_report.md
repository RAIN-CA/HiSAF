# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `1`
- Scenarios: `1, 2, 3, 4, 5, 6, 7, 8`

## Aggregate

- Mean reward across scenario means: `4.063952`
- Total done count: `68297`
- Success rate per done: `0.963439`
- Collision rate per done: `0.030382`
- Out-of-road rate per done: `0.005901`
- Fall rate per done: `0.000278`
- Timeout rate per done: `0.000000`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.160895 | 8725 | 0.924126 | 0.075874 | 0.000000 | 0.000000 | 0.000000 |
| 2 | 3.324663 | 8823 | 0.947864 | 0.044203 | 0.006687 | 0.001247 | 0.000000 |
| 3 | 3.680893 | 8477 | 0.958830 | 0.029610 | 0.011325 | 0.000236 | 0.000000 |
| 4 | 3.793925 | 8156 | 0.969348 | 0.012016 | 0.018514 | 0.000123 | 0.000000 |
| 5 | 3.598547 | 9255 | 0.953863 | 0.045705 | 0.000108 | 0.000324 | 0.000000 |
| 6 | 3.064776 | 6144 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 7 | 8.207026 | 10240 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 8 | 3.680893 | 8477 | 0.958830 | 0.029610 | 0.011325 | 0.000236 | 0.000000 |
