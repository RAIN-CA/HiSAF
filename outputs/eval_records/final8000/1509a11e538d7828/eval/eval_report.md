# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-DynamicTransfer-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `8`
- Scenarios: `11, 12, 13, 14`

## Aggregate

- Mean reward across scenario means: `3.113942`
- Total done count: `34819`
- Success rate per done: `0.927339`
- Collision rate per done: `0.062093`
- Out-of-road rate per done: `0.006433`
- Fall rate per done: `0.004021`
- Timeout rate per done: `0.000115`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | 2.980274 | 8292 | 0.927882 | 0.063193 | 0.003377 | 0.005427 | 0.000121 |
| 12 | 3.497551 | 9796 | 0.971111 | 0.026644 | 0.002042 | 0.000204 | 0.000000 |
| 13 | 2.947218 | 8311 | 0.880640 | 0.105162 | 0.007340 | 0.006738 | 0.000120 |
| 14 | 3.030726 | 8420 | 0.921971 | 0.059739 | 0.013658 | 0.004394 | 0.000238 |
