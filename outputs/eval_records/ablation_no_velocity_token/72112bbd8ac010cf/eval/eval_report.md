# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-DynamicTransfer-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_configurable`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-11_11-45-07_ppo_torch_ablation_no_velocity_token_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `1`
- Scenarios: `11, 12, 13, 14`

## Aggregate

- Mean reward across scenario means: `3.089685`
- Total done count: `34179`
- Success rate per done: `0.914012`
- Collision rate per done: `0.066240`
- Out-of-road rate per done: `0.011293`
- Fall rate per done: `0.008455`
- Timeout rate per done: `0.000000`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | 3.161272 | 8683 | 0.925256 | 0.069216 | 0.000115 | 0.005413 | 0.000000 |
| 12 | 3.121058 | 8782 | 0.904578 | 0.061717 | 0.029492 | 0.004213 | 0.000000 |
| 13 | 2.940651 | 8341 | 0.875914 | 0.109939 | 0.002877 | 0.011270 | 0.000000 |
| 14 | 3.135760 | 8373 | 0.950197 | 0.024364 | 0.012182 | 0.013257 | 0.000000 |
