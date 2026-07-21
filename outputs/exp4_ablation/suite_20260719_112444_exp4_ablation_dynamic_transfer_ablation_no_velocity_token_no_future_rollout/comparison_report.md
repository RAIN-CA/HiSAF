# HiSAF Cached Evaluation Suite Report

## Run configuration

- `labels=ablation_no_velocity_token_no_future_rollout`
- `baseline_label=ablation_no_velocity_token_no_future_rollout`
- `task=Isaac-HiSAF-Go2-Avoidance-DynamicTransfer-VelHist-Direct-v0`
- `model_type=temporal_predictive_lstm_configurable`
- `scenarios=11,12,13,14`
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
- `suite_root=/home/dion/workplace/HiSAF/hisaf/outputs/exp4_ablation/suite_20260719_112444_exp4_ablation_dynamic_transfer_ablation_no_velocity_token_no_future_rollout`
- `force=False`

## Aggregate comparison

| model | scenarios | mean_success | goal_reach_success | mean_collision | raw_out_of_road | termination_out_of_road | success_out_of_road | offset>5% | offset>10% | offset>15% | mean_fall | mean_reward |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ablation_no_velocity_token_no_future_rollout | 4 | 89.60% | 89.60% | 10.02% | 0.14% | 0.14% | 0.14% | 90.49% | 76.64% | 10.42% | 0.23% | 3.010715 |

## Delta vs `ablation_no_velocity_token_no_future_rollout`

| model | success_delta_pp | collision_delta_pp | out_of_road_delta_pp | reward_delta |
|---|---:|---:|---:|---:|

## Per-scenario success

| scenario | ablation_no_velocity_token_no_future_rollout |
|---:|---:|
| 11 | 96.37% |
| 12 | 99.90% |
| 13 | 78.37% |
| 14 | 83.78% |

## Per-scenario collision

| scenario | ablation_no_velocity_token_no_future_rollout |
|---:|---:|
| 11 | 3.49% |
| 12 | 0.10% |
| 13 | 20.70% |
| 14 | 15.82% |

## Data files

- Manifest: `/home/dion/workplace/HiSAF/hisaf/outputs/exp4_ablation/suite_20260719_112444_exp4_ablation_dynamic_transfer_ablation_no_velocity_token_no_future_rollout/eval_suite_manifest.csv`
- Raw results: `/home/dion/workplace/HiSAF/hisaf/outputs/exp4_ablation/suite_20260719_112444_exp4_ablation_dynamic_transfer_ablation_no_velocity_token_no_future_rollout/raw_eval_results.csv`
- Per-scenario summary: `/home/dion/workplace/HiSAF/hisaf/outputs/exp4_ablation/suite_20260719_112444_exp4_ablation_dynamic_transfer_ablation_no_velocity_token_no_future_rollout/per_scenario_summary.csv`
- Aggregate summary: `/home/dion/workplace/HiSAF/hisaf/outputs/exp4_ablation/suite_20260719_112444_exp4_ablation_dynamic_transfer_ablation_no_velocity_token_no_future_rollout/aggregate_summary.csv`
