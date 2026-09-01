# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_configurable`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-18_18-43-50_ppo_torch_ablation_no_velocity_token_no_future_rollout_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `1`
- Scenarios: `1, 2, 3, 4, 5, 6, 7, 8`

## Aggregate

- Mean reward across scenario means: `2.849732`
- Total done count: `61975`
- Success rate per done: `0.790819`
- Collision rate per done: `0.158822`
- Out-of-road rate per done: `0.000177`
- Fall rate per done: `0.001242`
- Timeout rate per done: `0.048955`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.229032 | 2831 | 0.202755 | 0.466620 | 0.000000 | 0.004945 | 0.326033 |
| 2 | 2.766507 | 8373 | 0.875194 | 0.116685 | 0.000358 | 0.000239 | 0.007524 |
| 3 | 3.073791 | 9620 | 0.804366 | 0.194075 | 0.000208 | 0.001351 | 0.000000 |
| 4 | 3.059123 | 9597 | 0.795353 | 0.204022 | 0.000208 | 0.000417 | 0.000000 |
| 5 | 3.084935 | 9632 | 0.805648 | 0.190926 | 0.000208 | 0.003218 | 0.000000 |
| 6 | -0.702699 | 2062 | 0.000000 | 0.006790 | 0.000000 | 0.000000 | 0.993210 |
| 7 | 8.213375 | 10240 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 8 | 3.073791 | 9620 | 0.804366 | 0.194075 | 0.000208 | 0.001351 | 0.000000 |
