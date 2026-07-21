# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-DynamicTransfer-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_configurable`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-13_07-25-53_ppo_torch_ablation_no_goal_cross_attn_decoder_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `1`
- Scenarios: `11, 12, 13, 14`

## Aggregate

- Mean reward across scenario means: `3.295762`
- Total done count: `36843`
- Success rate per done: `0.920528`
- Collision rate per done: `0.066091`
- Out-of-road rate per done: `0.004696`
- Fall rate per done: `0.008713`
- Timeout rate per done: `0.000000`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | 3.205967 | 9262 | 0.856079 | 0.122544 | 0.000864 | 0.020514 | 0.000000 |
| 12 | 3.578794 | 10096 | 0.986430 | 0.005250 | 0.008122 | 0.000198 | 0.000000 |
| 13 | 3.046785 | 8640 | 0.859144 | 0.125579 | 0.003704 | 0.011690 | 0.000000 |
| 14 | 3.351501 | 8845 | 0.972753 | 0.018315 | 0.005766 | 0.003166 | 0.000000 |
