# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-MultiDynamic-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Scenarios: `1, 2, 3, 4, 5, 6, 7, 8, 9, 10`

## Aggregate

- Mean reward across scenario means: `3.724995`
- Total done count: `87826`
- Success rate per done: `0.869606`
- Collision rate per done: `0.122743`
- Out-of-road rate per done: `0.005329`
- Fall rate per done: `0.002300`
- Timeout rate per done: `0.000046`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.078117 | 9235 | 0.832052 | 0.167840 | 0.000000 | 0.000108 | 0.000000 |
| 2 | 3.232921 | 8896 | 0.906475 | 0.079137 | 0.013714 | 0.000674 | 0.000000 |
| 3 | 3.572664 | 8611 | 0.940890 | 0.055046 | 0.002323 | 0.001742 | 0.000000 |
| 4 | 3.611650 | 8209 | 0.943111 | 0.048849 | 0.004507 | 0.003533 | 0.000000 |
| 5 | 3.537984 | 9268 | 0.936340 | 0.062365 | 0.000108 | 0.001295 | 0.000000 |
| 6 | 3.090624 | 6144 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 7 | 8.207026 | 10240 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 8 | 3.572664 | 8611 | 0.940890 | 0.055046 | 0.002323 | 0.001742 | 0.000000 |
| 9 | 2.821953 | 9099 | 0.715024 | 0.268271 | 0.011540 | 0.005056 | 0.000110 |
| 10 | 2.524344 | 9513 | 0.537370 | 0.437086 | 0.017134 | 0.008199 | 0.000315 |
