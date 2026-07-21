# HiSAF Cached Evaluation Suite Report

## Run configuration

- `labels=ablation_no_velocity_token`
- `baseline_label=ablation_no_velocity_token`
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
- `suite_root=/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260713_exp4_full_dynamic_transfer_configaware_2048env_v3_exp4_ablation_dynamic_transfer_ablation_no_velocity_token`
- `force=True`

## Aggregate comparison

| model | scenarios | mean_success | goal_reach_success | mean_collision | raw_out_of_road | termination_out_of_road | success_out_of_road | offset>5% | offset>10% | offset>15% | mean_fall | mean_reward |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ablation_no_velocity_token | 4 | 91.45% | 91.45% | 6.58% | 1.09% | 1.09% | 1.09% | 96.69% | 93.10% | 85.01% | 0.88% | 3.088890 |

## Delta vs `ablation_no_velocity_token`

| model | success_delta_pp | collision_delta_pp | out_of_road_delta_pp | reward_delta |
|---|---:|---:|---:|---:|

## Per-scenario success

| scenario | ablation_no_velocity_token |
|---:|---:|
| 11 | 92.72% |
| 12 | 90.45% |
| 13 | 87.56% |
| 14 | 95.05% |

## Per-scenario collision

| scenario | ablation_no_velocity_token |
|---:|---:|
| 11 | 6.68% |
| 12 | 6.15% |
| 13 | 11.13% |
| 14 | 2.38% |

## Data files

- Manifest: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260713_exp4_full_dynamic_transfer_configaware_2048env_v3_exp4_ablation_dynamic_transfer_ablation_no_velocity_token/eval_suite_manifest.csv`
- Raw results: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260713_exp4_full_dynamic_transfer_configaware_2048env_v3_exp4_ablation_dynamic_transfer_ablation_no_velocity_token/raw_eval_results.csv`
- Per-scenario summary: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260713_exp4_full_dynamic_transfer_configaware_2048env_v3_exp4_ablation_dynamic_transfer_ablation_no_velocity_token/per_scenario_summary.csv`
- Aggregate summary: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260713_exp4_full_dynamic_transfer_configaware_2048env_v3_exp4_ablation_dynamic_transfer_ablation_no_velocity_token/aggregate_summary.csv`
