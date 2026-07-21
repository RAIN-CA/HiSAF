# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-DynamicTransfer-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_configurable`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-11_11-45-07_ppo_torch_ablation_no_velocity_token_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `1`
- Scenarios: `11, 12, 13, 14`

## Aggregate

- Mean reward across scenario means: `3.086950`
- Total done count: `34113`
- Success rate per done: `0.914519`
- Collision rate per done: `0.065781`
- Out-of-road rate per done: `0.010934`
- Fall rate per done: `0.008706`
- Timeout rate per done: `0.000059`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | 3.159364 | 8646 | 0.928638 | 0.066042 | 0.000347 | 0.004858 | 0.000116 |
| 12 | 3.121503 | 8753 | 0.905061 | 0.060322 | 0.028904 | 0.005712 | 0.000000 |
| 13 | 2.931783 | 8344 | 0.874161 | 0.112776 | 0.002037 | 0.010906 | 0.000120 |
| 14 | 3.135148 | 8370 | 0.950060 | 0.024373 | 0.011947 | 0.013620 | 0.000000 |
