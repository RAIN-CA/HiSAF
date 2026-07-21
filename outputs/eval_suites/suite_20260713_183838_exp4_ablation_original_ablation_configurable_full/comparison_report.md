# HiSAF Cached Evaluation Suite Report

## Run configuration

- `labels=ablation_configurable_full`
- `baseline_label=ablation_configurable_full`
- `task=Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0`
- `model_type=temporal_predictive_lstm_configurable`
- `scenarios=1,2,3,4,5,6,7,8`
- `num_envs=64`
- `steps=300`
- `action_hold=1`
- `rounds=1`
- `success_road_tolerance_m=0.0`
- `success_multi_dynamic_road_tolerance_m=0.0`
- `success_ignore_out_of_road=0`
- `hard_road_tolerance_m=0.0`
- `multi_dynamic_hard_road_tolerance_m=0.0`
- `multi_dynamic_ignore_out_of_road_termination=0`
- `multi_dynamic_ignore_out_of_road_reward=0`
- `seed_base=42`
- `registry=configs/eval/exp4_model_registry_compat.csv`
- `record_root=outputs/eval_records`
- `suite_root=/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260713_183838_exp4_ablation_original_ablation_configurable_full`
- `force=True`

## Aggregate comparison

| model | scenarios | mean_success | goal_reach_success | mean_collision | raw_out_of_road | termination_out_of_road | success_out_of_road | offset>5% | offset>10% | offset>15% | mean_fall | mean_reward |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ablation_configurable_full | 8 | 98.63% | 98.63% | 1.17% | 0.20% | 0.20% | 0.20% | 95.12% | 84.96% | 48.44% | 0.00% | 3.842634 |

## Delta vs `ablation_configurable_full`

| model | success_delta_pp | collision_delta_pp | out_of_road_delta_pp | reward_delta |
|---|---:|---:|---:|---:|

## Per-scenario success

| scenario | ablation_configurable_full |
|---:|---:|
| 1 | 95.31% |
| 2 | 95.31% |
| 3 | 100.00% |
| 4 | 98.44% |
| 5 | 100.00% |
| 6 | 100.00% |
| 7 | 100.00% |
| 8 | 100.00% |

## Per-scenario collision

| scenario | ablation_configurable_full |
|---:|---:|
| 1 | 4.69% |
| 2 | 4.69% |
| 3 | 0.00% |
| 4 | 0.00% |
| 5 | 0.00% |
| 6 | 0.00% |
| 7 | 0.00% |
| 8 | 0.00% |

## Data files

- Manifest: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260713_183838_exp4_ablation_original_ablation_configurable_full/eval_suite_manifest.csv`
- Raw results: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260713_183838_exp4_ablation_original_ablation_configurable_full/raw_eval_results.csv`
- Per-scenario summary: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260713_183838_exp4_ablation_original_ablation_configurable_full/per_scenario_summary.csv`
- Aggregate summary: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260713_183838_exp4_ablation_original_ablation_configurable_full/aggregate_summary.csv`
