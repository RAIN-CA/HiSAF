# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-DynamicTransfer-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_configurable`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-13_07-25-53_ppo_torch_ablation_no_goal_cross_attn_decoder_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `1`
- Scenarios: `11, 12, 13, 14`

## Aggregate

- Mean reward across scenario means: `3.295988`
- Total done count: `36799`
- Success rate per done: `0.920895`
- Collision rate per done: `0.065002`
- Out-of-road rate per done: `0.004728`
- Fall rate per done: `0.009375`
- Timeout rate per done: `0.000000`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | 3.210247 | 9227 | 0.860843 | 0.117373 | 0.000325 | 0.021459 | 0.000000 |
| 12 | 3.582384 | 10117 | 0.986360 | 0.005140 | 0.007907 | 0.000593 | 0.000000 |
| 13 | 3.047795 | 8642 | 0.856630 | 0.125897 | 0.003240 | 0.014233 | 0.000000 |
| 14 | 3.343524 | 8813 | 0.971633 | 0.019176 | 0.007149 | 0.002042 | 0.000000 |
