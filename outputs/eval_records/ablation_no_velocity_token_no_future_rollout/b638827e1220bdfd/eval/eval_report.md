# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-DynamicTransfer-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_configurable`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-18_18-43-50_ppo_torch_ablation_no_velocity_token_no_future_rollout_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `1`
- Scenarios: `11, 12, 13, 14`

## Aggregate

- Mean reward across scenario means: `3.012265`
- Total done count: `34728`
- Success rate per done: `0.894552`
- Collision rate per done: `0.101906`
- Out-of-road rate per done: `0.001181`
- Fall rate per done: `0.002361`
- Timeout rate per done: `0.000000`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | 2.899773 | 8013 | 0.963310 | 0.035692 | 0.000250 | 0.000749 | 0.000000 |
| 12 | 3.162502 | 8778 | 0.999544 | 0.000456 | 0.000000 | 0.000000 | 0.000000 |
| 13 | 2.833051 | 8566 | 0.783329 | 0.208732 | 0.003502 | 0.004436 | 0.000000 |
| 14 | 3.153736 | 9371 | 0.839078 | 0.155907 | 0.000960 | 0.004055 | 0.000000 |
