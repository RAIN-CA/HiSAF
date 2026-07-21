# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-DynamicTransfer-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt`
- Num envs: `64`
- Steps per scenario: `300`
- Action hold: `4`
- Scenarios: `11, 12, 13, 14`

## Aggregate

- Mean reward across scenario means: `2.940807`
- Total done count: `258`
- Success rate per done: `0.937984`
- Collision rate per done: `0.062016`
- Out-of-road rate per done: `0.000000`
- Fall rate per done: `0.000000`
- Timeout rate per done: `0.000000`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | 2.835591 | 62 | 0.935484 | 0.064516 | 0.000000 | 0.000000 | 0.000000 |
| 12 | 3.103098 | 68 | 0.941176 | 0.058824 | 0.000000 | 0.000000 | 0.000000 |
| 13 | 2.920373 | 64 | 0.906250 | 0.093750 | 0.000000 | 0.000000 | 0.000000 |
| 14 | 2.904166 | 64 | 0.968750 | 0.031250 | 0.000000 | 0.000000 | 0.000000 |
