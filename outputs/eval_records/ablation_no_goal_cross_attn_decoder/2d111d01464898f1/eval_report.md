# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-DynamicTransfer-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_configurable`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-13_07-25-53_ppo_torch_ablation_no_goal_cross_attn_decoder_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `1`
- Scenarios: `11, 12, 13, 14`

## Aggregate

- Mean reward across scenario means: `3.294635`
- Total done count: `36796`
- Success rate per done: `0.921269`
- Collision rate per done: `0.064246`
- Out-of-road rate per done: `0.005789`
- Fall rate per done: `0.008697`
- Timeout rate per done: `0.000000`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | 3.204007 | 9190 | 0.862350 | 0.115125 | 0.000979 | 0.021545 | 0.000000 |
| 12 | 3.570983 | 10123 | 0.981824 | 0.005730 | 0.012052 | 0.000395 | 0.000000 |
| 13 | 3.052170 | 8662 | 0.859617 | 0.125491 | 0.003579 | 0.011314 | 0.000000 |
| 14 | 3.351382 | 8821 | 0.973699 | 0.018252 | 0.005782 | 0.002267 | 0.000000 |
