# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `1`
- Scenarios: `1, 2, 3, 4, 5, 6, 7, 8`

## Aggregate

- Mean reward across scenario means: `4.062572`
- Total done count: `68160`
- Success rate per done: `0.963028`
- Collision rate per done: `0.029827`
- Out-of-road rate per done: `0.006866`
- Fall rate per done: `0.000293`
- Timeout rate per done: `0.000000`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.162502 | 8678 | 0.930053 | 0.069947 | 0.000000 | 0.000000 | 0.000000 |
| 2 | 3.317364 | 8811 | 0.943707 | 0.047895 | 0.008172 | 0.000340 | 0.000000 |
| 3 | 3.679457 | 8456 | 0.956244 | 0.030511 | 0.012654 | 0.000591 | 0.000000 |
| 4 | 3.789410 | 8146 | 0.967100 | 0.010803 | 0.022097 | 0.000000 | 0.000000 |
| 5 | 3.600051 | 9229 | 0.955683 | 0.043342 | 0.000217 | 0.000758 | 0.000000 |
| 6 | 3.067680 | 6144 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 7 | 8.204656 | 10240 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 8 | 3.679457 | 8456 | 0.956244 | 0.030511 | 0.012654 | 0.000591 | 0.000000 |
