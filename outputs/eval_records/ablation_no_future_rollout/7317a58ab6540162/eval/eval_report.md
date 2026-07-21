# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_configurable`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-12_21-39-05_ppo_torch_ablation_no_future_rollout_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `1`
- Scenarios: `1, 2, 3, 4, 5, 6, 7, 8`

## Aggregate

- Mean reward across scenario means: `4.068423`
- Total done count: `70586`
- Success rate per done: `0.978735`
- Collision rate per done: `0.019211`
- Out-of-road rate per done: `0.000198`
- Fall rate per done: `0.001856`
- Timeout rate per done: `0.000000`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.288591 | 8466 | 0.966218 | 0.033664 | 0.000118 | 0.000000 | 0.000000 |
| 2 | 3.445042 | 8888 | 0.978510 | 0.016539 | 0.000000 | 0.004950 | 0.000000 |
| 3 | 3.592695 | 9197 | 0.972817 | 0.024573 | 0.000435 | 0.002175 | 0.000000 |
| 4 | 3.643438 | 9410 | 0.965143 | 0.031668 | 0.000106 | 0.003082 | 0.000000 |
| 5 | 3.549604 | 9044 | 0.978328 | 0.019239 | 0.000442 | 0.001990 | 0.000000 |
| 6 | 3.234858 | 6144 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 7 | 8.200458 | 10240 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 8 | 3.592695 | 9197 | 0.972817 | 0.024573 | 0.000435 | 0.002175 | 0.000000 |
