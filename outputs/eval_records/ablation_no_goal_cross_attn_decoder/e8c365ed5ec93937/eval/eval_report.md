# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_configurable`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-13_07-25-53_ppo_torch_ablation_no_goal_cross_attn_decoder_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `1`
- Scenarios: `1, 2, 3, 4, 5, 6, 7, 8`

## Aggregate

- Mean reward across scenario means: `3.946968`
- Total done count: `70823`
- Success rate per done: `0.921650`
- Collision rate per done: `0.065417`
- Out-of-road rate per done: `0.008557`
- Fall rate per done: `0.004363`
- Timeout rate per done: `0.000014`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2.937209 | 9415 | 0.747318 | 0.247371 | 0.000319 | 0.004886 | 0.000106 |
| 2 | 3.326346 | 9112 | 0.927239 | 0.071115 | 0.000110 | 0.001536 | 0.000000 |
| 3 | 3.524910 | 8918 | 0.930253 | 0.044405 | 0.018166 | 0.007176 | 0.000000 |
| 4 | 3.571825 | 9416 | 0.952421 | 0.044180 | 0.000000 | 0.003398 | 0.000000 |
| 5 | 3.505459 | 8660 | 0.905889 | 0.051732 | 0.032102 | 0.010277 | 0.000000 |
| 6 | 3.056243 | 6144 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 7 | 8.128839 | 10240 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 8 | 3.524910 | 8918 | 0.930253 | 0.044405 | 0.018166 | 0.007176 | 0.000000 |
