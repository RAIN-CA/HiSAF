# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_configurable`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-11_11-45-07_ppo_torch_ablation_no_velocity_token_8000/checkpoints/best_agent.pt`
- Num envs: `64`
- Steps per scenario: `300`
- Action hold: `1`
- Scenarios: `1, 2, 3, 4, 5, 6, 7, 8`

## Aggregate

- Mean reward across scenario means: `3.709194`
- Total done count: `508`
- Success rate per done: `0.929134`
- Collision rate per done: `0.053150`
- Out-of-road rate per done: `0.009843`
- Fall rate per done: `0.007874`
- Timeout rate per done: `0.000000`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2.788684 | 64 | 0.796875 | 0.203125 | 0.000000 | 0.000000 | 0.000000 |
| 2 | 2.827791 | 64 | 0.843750 | 0.125000 | 0.031250 | 0.000000 | 0.000000 |
| 3 | 3.211006 | 63 | 0.936508 | 0.031746 | 0.015873 | 0.015873 | 0.000000 |
| 4 | 3.101685 | 64 | 0.968750 | 0.031250 | 0.000000 | 0.000000 | 0.000000 |
| 5 | 3.347033 | 63 | 0.952381 | 0.000000 | 0.015873 | 0.031746 | 0.000000 |
| 6 | 3.244469 | 63 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 7 | 7.941878 | 64 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 8 | 3.211006 | 63 | 0.936508 | 0.031746 | 0.015873 | 0.015873 | 0.000000 |
