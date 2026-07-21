# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-MultiDynamic-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-06_03-29-55_ppo_torch_stageB_multidynamic2_basic_from_final_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Scenarios: `1, 2, 3, 4, 5, 6, 7, 8, 9, 10`

## Aggregate

- Mean reward across scenario means: `0.853866`
- Total done count: `84576`
- Success rate per done: `0.713299`
- Collision rate per done: `0.151331`
- Out-of-road rate per done: `0.102913`
- Fall rate per done: `0.031723`
- Timeout rate per done: `0.000910`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2.410633 | 8851 | 0.602418 | 0.372839 | 0.000000 | 0.019659 | 0.005084 |
| 2 | 2.173059 | 8359 | 0.550066 | 0.328508 | 0.095586 | 0.023328 | 0.002632 |
| 3 | 2.999069 | 8088 | 0.823442 | 0.013848 | 0.138477 | 0.024357 | 0.000000 |
| 4 | 3.356308 | 8775 | 0.915670 | 0.013105 | 0.069972 | 0.001254 | 0.000000 |
| 5 | 2.680861 | 7294 | 0.726488 | 0.013984 | 0.204826 | 0.054702 | 0.000000 |
| 6 | -2.312768 | 9584 | 0.389295 | 0.457012 | 0.064169 | 0.089211 | 0.000939 |
| 7 | -11.697975 | 7629 | 0.737187 | 0.000000 | 0.206056 | 0.056757 | 0.000000 |
| 8 | 2.999069 | 8088 | 0.823442 | 0.013848 | 0.138477 | 0.024357 | 0.000000 |
| 9 | 3.050767 | 8740 | 0.868307 | 0.051945 | 0.071281 | 0.008696 | 0.000000 |
| 10 | 2.879640 | 9168 | 0.741710 | 0.161213 | 0.081479 | 0.015925 | 0.000109 |
