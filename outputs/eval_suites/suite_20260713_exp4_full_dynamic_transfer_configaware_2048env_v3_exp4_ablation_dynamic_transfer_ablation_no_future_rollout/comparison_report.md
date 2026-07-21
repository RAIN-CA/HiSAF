# HiSAF Cached Evaluation Suite Report

## Run configuration

- `labels=ablation_no_future_rollout`
- `baseline_label=ablation_no_future_rollout`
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
- `suite_root=/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260713_exp4_full_dynamic_transfer_configaware_2048env_v3_exp4_ablation_dynamic_transfer_ablation_no_future_rollout`
- `force=True`

## Aggregate comparison

| model | scenarios | mean_success | goal_reach_success | mean_collision | raw_out_of_road | termination_out_of_road | success_out_of_road | offset>5% | offset>10% | offset>15% | mean_fall | mean_reward |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ablation_no_future_rollout | 4 | 89.11% | 89.11% | 8.99% | 0.56% | 0.56% | 0.56% | 88.10% | 71.25% | 23.28% | 1.27% | 3.262270 |

## Delta vs `ablation_no_future_rollout`

| model | success_delta_pp | collision_delta_pp | out_of_road_delta_pp | reward_delta |
|---|---:|---:|---:|---:|

## Per-scenario success

| scenario | ablation_no_future_rollout |
|---:|---:|
| 11 | 74.63% |
| 12 | 99.71% |
| 13 | 85.97% |
| 14 | 96.14% |

## Per-scenario collision

| scenario | ablation_no_future_rollout |
|---:|---:|
| 11 | 19.98% |
| 12 | 0.28% |
| 13 | 12.44% |
| 14 | 3.25% |

## Data files

- Manifest: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260713_exp4_full_dynamic_transfer_configaware_2048env_v3_exp4_ablation_dynamic_transfer_ablation_no_future_rollout/eval_suite_manifest.csv`
- Raw results: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260713_exp4_full_dynamic_transfer_configaware_2048env_v3_exp4_ablation_dynamic_transfer_ablation_no_future_rollout/raw_eval_results.csv`
- Per-scenario summary: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260713_exp4_full_dynamic_transfer_configaware_2048env_v3_exp4_ablation_dynamic_transfer_ablation_no_future_rollout/per_scenario_summary.csv`
- Aggregate summary: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260713_exp4_full_dynamic_transfer_configaware_2048env_v3_exp4_ablation_dynamic_transfer_ablation_no_future_rollout/aggregate_summary.csv`
