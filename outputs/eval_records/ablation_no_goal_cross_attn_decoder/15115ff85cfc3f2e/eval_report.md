# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-DynamicTransfer-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_configurable`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-13_07-25-53_ppo_torch_ablation_no_goal_cross_attn_decoder_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `1`
- Scenarios: `11, 12, 13, 14`

## Aggregate

- Mean reward across scenario means: `3.293405`
- Total done count: `36748`
- Success rate per done: `0.921030`
- Collision rate per done: `0.064820`
- Out-of-road rate per done: `0.005116`
- Fall rate per done: `0.008980`
- Timeout rate per done: `0.000054`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | 3.210249 | 9197 | 0.862673 | 0.116777 | 0.000761 | 0.019789 | 0.000000 |
| 12 | 3.576239 | 10109 | 0.984667 | 0.006331 | 0.008507 | 0.000495 | 0.000000 |
| 13 | 3.041781 | 8621 | 0.856745 | 0.125507 | 0.004060 | 0.013456 | 0.000232 |
| 14 | 3.345351 | 8821 | 0.971772 | 0.018365 | 0.006802 | 0.003061 | 0.000000 |
