# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-MultiDynamic-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-08_08-03-39_ppo_torch_stageB_mixed_1to8_plus9x4_flexible_anchor_no_offroad_from_final_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Scenarios: `1, 2, 3, 4, 5, 6, 7, 8`

## Aggregate

- Mean reward across scenario means: `0.381825`
- Total done count: `84265`
- Success rate per done: `0.534872`
- Collision rate per done: `0.068569`
- Out-of-road rate per done: `0.380395`
- Fall rate per done: `0.016602`
- Timeout rate per done: `0.000036`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2.839708 | 10469 | 0.577324 | 0.000000 | 0.422676 | 0.000000 | 0.000000 |
| 2 | 2.545422 | 10628 | 0.468762 | 0.165036 | 0.362721 | 0.004328 | 0.000188 |
| 3 | 3.051532 | 10141 | 0.584755 | 0.038261 | 0.372251 | 0.005522 | 0.000000 |
| 4 | 2.862507 | 10393 | 0.596940 | 0.000000 | 0.403060 | 0.000000 | 0.000000 |
| 5 | 3.247965 | 9933 | 0.571127 | 0.080137 | 0.339273 | 0.010671 | 0.000000 |
| 6 | -1.808992 | 12133 | 0.342537 | 0.202093 | 0.361823 | 0.093547 | 0.000082 |
| 7 | -12.735074 | 10427 | 0.590007 | 0.000000 | 0.409993 | 0.000000 | 0.000000 |
| 8 | 3.051532 | 10141 | 0.584755 | 0.038261 | 0.372251 | 0.005522 | 0.000000 |
