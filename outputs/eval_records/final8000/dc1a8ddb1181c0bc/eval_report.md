# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-DynamicTransfer-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `8`
- Scenarios: `11, 12, 13, 14`

## Aggregate

- Mean reward across scenario means: `3.114600`
- Total done count: `34819`
- Success rate per done: `0.927281`
- Collision rate per done: `0.062552`
- Out-of-road rate per done: `0.005744`
- Fall rate per done: `0.004394`
- Timeout rate per done: `0.000029`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | 2.986872 | 8341 | 0.920873 | 0.069176 | 0.003117 | 0.006714 | 0.000120 |
| 12 | 3.500573 | 9807 | 0.970429 | 0.027429 | 0.002141 | 0.000000 | 0.000000 |
| 13 | 2.938058 | 8268 | 0.883648 | 0.103169 | 0.005685 | 0.007499 | 0.000000 |
| 14 | 3.032896 | 8403 | 0.926217 | 0.057003 | 0.012615 | 0.004165 | 0.000000 |
