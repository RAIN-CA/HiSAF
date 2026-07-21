# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-MultiDynamic-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-06_15-44-49_ppo_torch_stageB_mixed_1to8_plus9x2_randgap_basic_from_final_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Scenarios: `1, 2, 3, 4, 5, 6, 7, 8, 9, 10`

## Aggregate

- Mean reward across scenario means: `1.707921`
- Total done count: `88801`
- Success rate per done: `0.795847`
- Collision rate per done: `0.113726`
- Out-of-road rate per done: `0.072285`
- Fall rate per done: `0.018007`
- Timeout rate per done: `0.000248`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.213347 | 8523 | 0.954945 | 0.000000 | 0.045055 | 0.000000 | 0.000000 |
| 2 | 2.341651 | 8364 | 0.659015 | 0.326758 | 0.003587 | 0.008011 | 0.002630 |
| 3 | 3.191167 | 8978 | 0.851971 | 0.052127 | 0.082646 | 0.013366 | 0.000000 |
| 4 | 3.318221 | 8194 | 0.999756 | 0.000244 | 0.000000 | 0.000000 | 0.000000 |
| 5 | 3.011832 | 9181 | 0.709073 | 0.104999 | 0.159133 | 0.026794 | 0.000000 |
| 6 | -0.050972 | 9609 | 0.750859 | 0.155791 | 0.029347 | 0.064002 | 0.000000 |
| 7 | -6.259166 | 8192 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 8 | 3.191167 | 8978 | 0.851971 | 0.052127 | 0.082646 | 0.013366 | 0.000000 |
| 9 | 2.658192 | 9280 | 0.672737 | 0.155065 | 0.150862 | 0.021444 | 0.000000 |
| 10 | 2.463769 | 9502 | 0.565249 | 0.266049 | 0.145022 | 0.024416 | 0.000000 |
