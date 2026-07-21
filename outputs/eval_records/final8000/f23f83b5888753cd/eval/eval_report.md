# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-DynamicTransfer-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `8`
- Scenarios: `11, 12, 13, 14`

## Aggregate

- Mean reward across scenario means: `3.115460`
- Total done count: `34858`
- Success rate per done: `0.926186`
- Collision rate per done: `0.063314`
- Out-of-road rate per done: `0.006541`
- Fall rate per done: `0.003959`
- Timeout rate per done: `0.000000`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | 2.974282 | 8316 | 0.919192 | 0.070106 | 0.004570 | 0.006133 | 0.000000 |
| 12 | 3.501023 | 9803 | 0.970825 | 0.027543 | 0.001632 | 0.000000 | 0.000000 |
| 13 | 2.941431 | 8323 | 0.878529 | 0.104169 | 0.009852 | 0.007449 | 0.000000 |
| 14 | 3.045103 | 8416 | 0.928232 | 0.057866 | 0.010932 | 0.002971 | 0.000000 |
