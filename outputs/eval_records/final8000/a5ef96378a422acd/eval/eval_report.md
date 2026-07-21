# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `4`
- Scenarios: `1, 2, 3, 4, 5, 6, 7, 8`

## Aggregate

- Mean reward across scenario means: `4.043438`
- Total done count: `67833`
- Success rate per done: `0.965445`
- Collision rate per done: `0.027936`
- Out-of-road rate per done: `0.006369`
- Fall rate per done: `0.000251`
- Timeout rate per done: `0.000000`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.139306 | 8594 | 0.938911 | 0.060973 | 0.000000 | 0.000116 | 0.000000 |
| 2 | 3.292074 | 8743 | 0.945442 | 0.043463 | 0.010637 | 0.000458 | 0.000000 |
| 3 | 3.661392 | 8410 | 0.961950 | 0.027943 | 0.009869 | 0.000238 | 0.000000 |
| 4 | 3.751262 | 8106 | 0.969775 | 0.008882 | 0.021095 | 0.000247 | 0.000000 |
| 5 | 3.581843 | 9186 | 0.950250 | 0.048879 | 0.000218 | 0.000653 | 0.000000 |
| 6 | 3.052336 | 6144 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 7 | 8.207904 | 10240 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 8 | 3.661392 | 8410 | 0.961950 | 0.027943 | 0.009869 | 0.000238 | 0.000000 |
