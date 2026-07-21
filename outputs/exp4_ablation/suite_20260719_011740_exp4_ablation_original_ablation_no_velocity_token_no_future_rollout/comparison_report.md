# HiSAF Cached Evaluation Suite Report

## Run configuration

- `labels=ablation_no_velocity_token_no_future_rollout`
- `baseline_label=ablation_no_velocity_token_no_future_rollout`
- `task=Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0`
- `model_type=temporal_predictive_lstm_configurable`
- `scenarios=1,2,3,4,5,6,7,8`
- `num_envs=2048`
- `steps=1000`
- `action_hold=1`
- `rounds=3`
- `success_road_tolerance_m=0.0`
- `success_multi_dynamic_road_tolerance_m=0.0`
- `success_ignore_out_of_road=0`
- `hard_road_tolerance_m=0.0`
- `multi_dynamic_hard_road_tolerance_m=0.0`
- `multi_dynamic_ignore_out_of_road_termination=0`
- `multi_dynamic_ignore_out_of_road_reward=0`
- `seed_base=42`
- `registry=configs/eval/exp4_model_registry.csv`
- `record_root=outputs/eval_records`
- `suite_root=/home/dion/workplace/HiSAF/hisaf/outputs/exp4_ablation/suite_20260719_011740_exp4_ablation_original_ablation_no_velocity_token_no_future_rollout`
- `force=False`

## Aggregate comparison

| model | scenarios | mean_success | goal_reach_success | mean_collision | raw_out_of_road | termination_out_of_road | success_out_of_road | offset>5% | offset>10% | offset>15% | mean_fall | mean_reward |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ablation_no_velocity_token_no_future_rollout | 8 | 66.26% | 66.26% | 17.25% | 0.02% | 0.02% | 0.02% | 90.82% | 77.82% | 22.54% | 0.12% | 2.847360 |

## Delta vs `ablation_no_velocity_token_no_future_rollout`

| model | success_delta_pp | collision_delta_pp | out_of_road_delta_pp | reward_delta |
|---|---:|---:|---:|---:|

## Per-scenario success

| scenario | ablation_no_velocity_token_no_future_rollout |
|---:|---:|
| 1 | 21.22% |
| 2 | 87.20% |
| 3 | 80.42% |
| 4 | 79.83% |
| 5 | 80.94% |
| 6 | 0.02% |
| 7 | 100.00% |
| 8 | 80.42% |

## Per-scenario collision

| scenario | ablation_no_velocity_token_no_future_rollout |
|---:|---:|
| 1 | 47.69% |
| 2 | 11.89% |
| 3 | 19.41% |
| 4 | 20.08% |
| 5 | 18.74% |
| 6 | 0.79% |
| 7 | 0.00% |
| 8 | 19.41% |

## Data files

- Manifest: `/home/dion/workplace/HiSAF/hisaf/outputs/exp4_ablation/suite_20260719_011740_exp4_ablation_original_ablation_no_velocity_token_no_future_rollout/eval_suite_manifest.csv`
- Raw results: `/home/dion/workplace/HiSAF/hisaf/outputs/exp4_ablation/suite_20260719_011740_exp4_ablation_original_ablation_no_velocity_token_no_future_rollout/raw_eval_results.csv`
- Per-scenario summary: `/home/dion/workplace/HiSAF/hisaf/outputs/exp4_ablation/suite_20260719_011740_exp4_ablation_original_ablation_no_velocity_token_no_future_rollout/per_scenario_summary.csv`
- Aggregate summary: `/home/dion/workplace/HiSAF/hisaf/outputs/exp4_ablation/suite_20260719_011740_exp4_ablation_original_ablation_no_velocity_token_no_future_rollout/aggregate_summary.csv`
