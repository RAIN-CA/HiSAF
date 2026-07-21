# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-DynamicTransfer-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `4`
- Scenarios: `11, 12, 13, 14`

## Aggregate

- Mean reward across scenario means: `3.128045`
- Total done count: `34900`
- Success rate per done: `0.928424`
- Collision rate per done: `0.061519`
- Out-of-road rate per done: `0.006246`
- Fall rate per done: `0.003840`
- Timeout rate per done: `0.000029`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | 2.998293 | 8381 | 0.916478 | 0.070755 | 0.005250 | 0.007398 | 0.000119 |
| 12 | 3.501536 | 9690 | 0.985759 | 0.014035 | 0.000206 | 0.000000 | 0.000000 |
| 13 | 2.956924 | 8356 | 0.877812 | 0.108066 | 0.008258 | 0.006103 | 0.000000 |
| 14 | 3.055426 | 8473 | 0.924584 | 0.060781 | 0.012156 | 0.002478 | 0.000000 |
