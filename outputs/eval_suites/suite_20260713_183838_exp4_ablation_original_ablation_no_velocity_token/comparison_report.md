# HiSAF Cached Evaluation Suite Report

## Run configuration

- `labels=ablation_no_velocity_token`
- `baseline_label=ablation_no_velocity_token`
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
- `suite_root=/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260713_183838_exp4_ablation_original_ablation_no_velocity_token`
- `force=True`

## Aggregate comparison

| model | scenarios | mean_success | goal_reach_success | mean_collision | raw_out_of_road | termination_out_of_road | success_out_of_road | offset>5% | offset>10% | offset>15% | mean_fall | mean_reward |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ablation_no_velocity_token | 8 | 92.93% | 92.93% | 5.29% | 0.99% | 0.99% | 0.99% | 97.45% | 93.33% | 83.95% | 0.79% | 3.709194 |

## Delta vs `ablation_no_velocity_token`

| model | success_delta_pp | collision_delta_pp | out_of_road_delta_pp | reward_delta |
|---|---:|---:|---:|---:|

## Per-scenario success

| scenario | ablation_no_velocity_token |
|---:|---:|
| 1 | 79.69% |
| 2 | 84.38% |
| 3 | 93.65% |
| 4 | 96.88% |
| 5 | 95.24% |
| 6 | 100.00% |
| 7 | 100.00% |
| 8 | 93.65% |

## Per-scenario collision

| scenario | ablation_no_velocity_token |
|---:|---:|
| 1 | 20.31% |
| 2 | 12.50% |
| 3 | 3.17% |
| 4 | 3.12% |
| 5 | 0.00% |
| 6 | 0.00% |
| 7 | 0.00% |
| 8 | 3.17% |

## Data files

- Manifest: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260713_183838_exp4_ablation_original_ablation_no_velocity_token/eval_suite_manifest.csv`
- Raw results: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260713_183838_exp4_ablation_original_ablation_no_velocity_token/raw_eval_results.csv`
- Per-scenario summary: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260713_183838_exp4_ablation_original_ablation_no_velocity_token/per_scenario_summary.csv`
- Aggregate summary: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260713_183838_exp4_ablation_original_ablation_no_velocity_token/aggregate_summary.csv`
