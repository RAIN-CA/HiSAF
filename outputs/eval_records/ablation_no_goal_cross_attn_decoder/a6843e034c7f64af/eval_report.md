# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-DynamicTransfer-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_configurable`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-13_07-25-53_ppo_torch_ablation_no_goal_cross_attn_decoder_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `1`
- Scenarios: `11, 12, 13, 14`

## Aggregate

- Mean reward across scenario means: `3.296732`
- Total done count: `36789`
- Success rate per done: `0.921471`
- Collision rate per done: `0.065536`
- Out-of-road rate per done: `0.004920`
- Fall rate per done: `0.008046`
- Timeout rate per done: `0.000027`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | 3.213334 | 9197 | 0.864195 | 0.115364 | 0.000870 | 0.019572 | 0.000000 |
| 12 | 3.577712 | 10115 | 0.984973 | 0.005240 | 0.009293 | 0.000494 | 0.000000 |
| 13 | 3.041698 | 8651 | 0.855277 | 0.129465 | 0.004046 | 0.011097 | 0.000116 |
| 14 | 3.354183 | 8826 | 0.973261 | 0.020054 | 0.004985 | 0.001700 | 0.000000 |
