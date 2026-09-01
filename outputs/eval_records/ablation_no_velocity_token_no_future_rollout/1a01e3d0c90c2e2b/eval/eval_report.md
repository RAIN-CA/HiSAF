# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_configurable`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-18_18-43-50_ppo_torch_ablation_no_velocity_token_no_future_rollout_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `1`
- Scenarios: `1, 2, 3, 4, 5, 6, 7, 8`

## Aggregate

- Mean reward across scenario means: `2.853608`
- Total done count: `62054`
- Success rate per done: `0.793293`
- Collision rate per done: `0.157589`
- Out-of-road rate per done: `0.000306`
- Fall rate per done: `0.001031`
- Timeout rate per done: `0.047781`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.267580 | 2953 | 0.218083 | 0.488656 | 0.000339 | 0.004064 | 0.288859 |
| 2 | 2.757527 | 8320 | 0.881490 | 0.110337 | 0.000000 | 0.000120 | 0.008053 |
| 3 | 3.074853 | 9627 | 0.805962 | 0.192272 | 0.000415 | 0.001350 | 0.000000 |
| 4 | 3.071686 | 9642 | 0.801286 | 0.198195 | 0.000104 | 0.000415 | 0.000000 |
| 5 | 3.077969 | 9575 | 0.810862 | 0.186005 | 0.000940 | 0.002193 | 0.000000 |
| 6 | -0.698293 | 2070 | 0.000483 | 0.011594 | 0.000000 | 0.000000 | 0.987923 |
| 7 | 8.202690 | 10240 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 8 | 3.074853 | 9627 | 0.805962 | 0.192272 | 0.000415 | 0.001350 | 0.000000 |
