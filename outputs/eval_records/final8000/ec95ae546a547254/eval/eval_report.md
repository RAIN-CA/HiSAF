# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `1`
- Scenarios: `1, 2, 3, 4, 5, 6, 7, 8`

## Aggregate

- Mean reward across scenario means: `4.068108`
- Total done count: `68103`
- Success rate per done: `0.964950`
- Collision rate per done: `0.028633`
- Out-of-road rate per done: `0.006123`
- Fall rate per done: `0.000294`
- Timeout rate per done: `0.000000`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.166089 | 8672 | 0.931504 | 0.068496 | 0.000000 | 0.000000 | 0.000000 |
| 2 | 3.324574 | 8807 | 0.948791 | 0.043715 | 0.006699 | 0.000795 | 0.000000 |
| 3 | 3.692106 | 8441 | 0.961142 | 0.027722 | 0.010781 | 0.000355 | 0.000000 |
| 4 | 3.786763 | 8134 | 0.965945 | 0.012786 | 0.021269 | 0.000000 | 0.000000 |
| 5 | 3.604785 | 9224 | 0.955659 | 0.043257 | 0.000325 | 0.000759 | 0.000000 |
| 6 | 3.065067 | 6144 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 7 | 8.213375 | 10240 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 8 | 3.692106 | 8441 | 0.961142 | 0.027722 | 0.010781 | 0.000355 | 0.000000 |
