# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `1`
- Scenarios: `1, 2, 3, 4, 5, 6, 7, 8`

## Aggregate

- Mean reward across scenario means: `4.065557`
- Total done count: `68059`
- Success rate per done: `0.964575`
- Collision rate per done: `0.029195`
- Out-of-road rate per done: `0.005936`
- Fall rate per done: `0.000250`
- Timeout rate per done: `0.000044`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.166445 | 8637 | 0.936320 | 0.063680 | 0.000000 | 0.000000 | 0.000000 |
| 2 | 3.319647 | 8839 | 0.942641 | 0.048987 | 0.007806 | 0.000566 | 0.000000 |
| 3 | 3.693673 | 8442 | 0.960081 | 0.030680 | 0.008884 | 0.000237 | 0.000118 |
| 4 | 3.779131 | 8152 | 0.963935 | 0.013371 | 0.022571 | 0.000123 | 0.000000 |
| 5 | 3.600150 | 9163 | 0.957874 | 0.041144 | 0.000109 | 0.000764 | 0.000109 |
| 6 | 3.069046 | 6144 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 7 | 8.202690 | 10240 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 8 | 3.693673 | 8442 | 0.960081 | 0.030680 | 0.008884 | 0.000237 | 0.000118 |
