# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `8`
- Scenarios: `1, 2, 3, 4, 5, 6, 7, 8`

## Aggregate

- Mean reward across scenario means: `3.990005`
- Total done count: `67436`
- Success rate per done: `0.961311`
- Collision rate per done: `0.029509`
- Out-of-road rate per done: `0.008675`
- Fall rate per done: `0.000504`
- Timeout rate per done: `0.000015`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.080640 | 8524 | 0.935359 | 0.064524 | 0.000000 | 0.000117 | 0.000000 |
| 2 | 3.234141 | 8690 | 0.935558 | 0.046145 | 0.017261 | 0.001036 | 0.000115 |
| 3 | 3.578007 | 8394 | 0.955087 | 0.030379 | 0.013819 | 0.000715 | 0.000000 |
| 4 | 3.612449 | 7983 | 0.961293 | 0.012527 | 0.025179 | 0.001002 | 0.000000 |
| 5 | 3.563306 | 9067 | 0.952024 | 0.047314 | 0.000221 | 0.000441 | 0.000000 |
| 6 | 3.065618 | 6144 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 7 | 8.207875 | 10240 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 8 | 3.578007 | 8394 | 0.955087 | 0.030379 | 0.013819 | 0.000715 | 0.000000 |
