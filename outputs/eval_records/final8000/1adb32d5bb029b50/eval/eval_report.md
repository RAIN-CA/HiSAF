# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-DynamicTransfer-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `1`
- Scenarios: `11, 12, 13, 14`

## Aggregate

- Mean reward across scenario means: `3.128709`
- Total done count: `34875`
- Success rate per done: `0.925333`
- Collision rate per done: `0.064287`
- Out-of-road rate per done: `0.006652`
- Fall rate per done: `0.003699`
- Timeout rate per done: `0.000029`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | 3.001465 | 8380 | 0.915036 | 0.071002 | 0.005967 | 0.007995 | 0.000000 |
| 12 | 3.483637 | 9600 | 0.987604 | 0.012292 | 0.000104 | 0.000000 | 0.000000 |
| 13 | 2.974151 | 8381 | 0.874001 | 0.110727 | 0.008710 | 0.006562 | 0.000000 |
| 14 | 3.055584 | 8514 | 0.915786 | 0.070590 | 0.012685 | 0.000822 | 0.000117 |
