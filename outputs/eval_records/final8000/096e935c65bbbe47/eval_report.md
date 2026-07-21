# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-MultiDynamic-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Scenarios: `1, 2, 3, 4, 5, 6, 7, 8, 9, 10`

## Aggregate

- Mean reward across scenario means: `3.729302`
- Total done count: `87945`
- Success rate per done: `0.869020`
- Collision rate per done: `0.122793`
- Out-of-road rate per done: `0.005958`
- Fall rate per done: `0.002217`
- Timeout rate per done: `0.000023`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.073350 | 9251 | 0.831261 | 0.168630 | 0.000000 | 0.000108 | 0.000000 |
| 2 | 3.233578 | 8860 | 0.910271 | 0.074605 | 0.014560 | 0.000451 | 0.000113 |
| 3 | 3.587548 | 8603 | 0.940602 | 0.055097 | 0.002325 | 0.001976 | 0.000000 |
| 4 | 3.614313 | 8227 | 0.946396 | 0.045703 | 0.004376 | 0.003403 | 0.000122 |
| 5 | 3.560923 | 9364 | 0.938381 | 0.060231 | 0.000214 | 0.001175 | 0.000000 |
| 6 | 3.085397 | 6144 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 7 | 8.209435 | 10240 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 8 | 3.587548 | 8603 | 0.940602 | 0.055097 | 0.002325 | 0.001976 | 0.000000 |
| 9 | 2.824842 | 9133 | 0.710719 | 0.273842 | 0.011825 | 0.003723 | 0.000000 |
| 10 | 2.516085 | 9520 | 0.529307 | 0.440021 | 0.021954 | 0.008718 | 0.000000 |
