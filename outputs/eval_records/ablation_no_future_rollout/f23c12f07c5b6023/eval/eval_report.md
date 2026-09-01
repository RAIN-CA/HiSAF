# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_configurable`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-12_21-39-05_ppo_torch_ablation_no_future_rollout_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `1`
- Scenarios: `1, 2, 3, 4, 5, 6, 7, 8`

## Aggregate

- Mean reward across scenario means: `4.069834`
- Total done count: `70578`
- Success rate per done: `0.979441`
- Collision rate per done: `0.017683`
- Out-of-road rate per done: `0.000269`
- Fall rate per done: `0.002593`
- Timeout rate per done: `0.000014`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.289714 | 8457 | 0.967719 | 0.032281 | 0.000000 | 0.000000 | 0.000000 |
| 2 | 3.442686 | 8856 | 0.981707 | 0.011856 | 0.000113 | 0.006323 | 0.000000 |
| 3 | 3.601666 | 9226 | 0.974203 | 0.022328 | 0.000434 | 0.003035 | 0.000000 |
| 4 | 3.646669 | 9412 | 0.966320 | 0.029643 | 0.000319 | 0.003719 | 0.000000 |
| 5 | 3.539719 | 9017 | 0.975269 | 0.019851 | 0.000776 | 0.003992 | 0.000111 |
| 6 | 3.233859 | 6144 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 7 | 8.202690 | 10240 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 8 | 3.601666 | 9226 | 0.974203 | 0.022328 | 0.000434 | 0.003035 | 0.000000 |
