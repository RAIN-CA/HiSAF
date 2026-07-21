# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `2`
- Scenarios: `1, 2, 3, 4, 5, 6, 7, 8`

## Aggregate

- Mean reward across scenario means: `4.062571`
- Total done count: `67941`
- Success rate per done: `0.964425`
- Collision rate per done: `0.029261`
- Out-of-road rate per done: `0.006094`
- Fall rate per done: `0.000221`
- Timeout rate per done: `0.000000`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.152960 | 8644 | 0.931513 | 0.068487 | 0.000000 | 0.000000 | 0.000000 |
| 2 | 3.301772 | 8788 | 0.939918 | 0.050865 | 0.008876 | 0.000341 | 0.000000 |
| 3 | 3.686229 | 8443 | 0.961270 | 0.028781 | 0.009594 | 0.000355 | 0.000000 |
| 4 | 3.785577 | 8119 | 0.968592 | 0.010223 | 0.021062 | 0.000123 | 0.000000 |
| 5 | 3.589928 | 9120 | 0.957456 | 0.041667 | 0.000329 | 0.000548 | 0.000000 |
| 6 | 3.092674 | 6144 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 7 | 8.205197 | 10240 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 8 | 3.686229 | 8443 | 0.961270 | 0.028781 | 0.009594 | 0.000355 | 0.000000 |
