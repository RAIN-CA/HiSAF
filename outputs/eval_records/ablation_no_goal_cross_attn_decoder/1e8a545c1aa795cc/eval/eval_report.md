# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_configurable`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-13_07-25-53_ppo_torch_ablation_no_goal_cross_attn_decoder_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `1`
- Scenarios: `1, 2, 3, 4, 5, 6, 7, 8`

## Aggregate

- Mean reward across scenario means: `3.941953`
- Total done count: `70709`
- Success rate per done: `0.922598`
- Collision rate per done: `0.064377`
- Out-of-road rate per done: `0.007920`
- Fall rate per done: `0.005063`
- Timeout rate per done: `0.000042`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2.943750 | 9411 | 0.750505 | 0.243120 | 0.000000 | 0.006057 | 0.000319 |
| 2 | 3.326335 | 9090 | 0.931023 | 0.067217 | 0.000000 | 0.001760 | 0.000000 |
| 3 | 3.518446 | 8907 | 0.930729 | 0.046817 | 0.015157 | 0.007298 | 0.000000 |
| 4 | 3.559444 | 9372 | 0.953158 | 0.042254 | 0.000000 | 0.004588 | 0.000000 |
| 5 | 3.490216 | 8638 | 0.904492 | 0.048970 | 0.033573 | 0.012966 | 0.000000 |
| 6 | 3.058208 | 6144 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 7 | 8.120780 | 10240 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 8 | 3.518446 | 8907 | 0.930729 | 0.046817 | 0.015157 | 0.007298 | 0.000000 |
