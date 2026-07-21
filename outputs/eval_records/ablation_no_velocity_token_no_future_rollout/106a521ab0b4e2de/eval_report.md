# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_configurable`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-18_18-43-50_ppo_torch_ablation_no_velocity_token_no_future_rollout_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `1`
- Scenarios: `1, 2, 3, 4, 5, 6, 7, 8`

## Aggregate

- Mean reward across scenario means: `2.852348`
- Total done count: `61899`
- Success rate per done: `0.794795`
- Collision rate per done: `0.155366`
- Out-of-road rate per done: `0.000194`
- Fall rate per done: `0.000985`
- Timeout rate per done: `0.048660`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.264718 | 2937 | 0.220974 | 0.470889 | 0.000340 | 0.004086 | 0.303711 |
| 2 | 2.744273 | 8322 | 0.873588 | 0.116919 | 0.000240 | 0.000360 | 0.008892 |
| 3 | 3.073342 | 9581 | 0.808997 | 0.189542 | 0.000209 | 0.001252 | 0.000000 |
| 4 | 3.079309 | 9588 | 0.809554 | 0.190029 | 0.000209 | 0.000209 | 0.000000 |
| 5 | 3.084547 | 9589 | 0.810616 | 0.186985 | 0.000313 | 0.002086 | 0.000000 |
| 6 | -0.701206 | 2061 | 0.000485 | 0.006793 | 0.000000 | 0.000000 | 0.992722 |
| 7 | 8.200458 | 10240 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 8 | 3.073342 | 9581 | 0.808997 | 0.189542 | 0.000209 | 0.001252 | 0.000000 |
