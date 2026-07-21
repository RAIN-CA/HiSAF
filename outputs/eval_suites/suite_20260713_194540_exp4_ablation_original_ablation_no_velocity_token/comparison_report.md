# HiSAF Cached Evaluation Suite Report

## Run configuration

- `labels=ablation_no_velocity_token`
- `baseline_label=ablation_no_velocity_token`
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
- `suite_root=/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260713_194540_exp4_ablation_original_ablation_no_velocity_token`
- `force=True`

## Aggregate comparison

| model | scenarios | mean_success | goal_reach_success | mean_collision | raw_out_of_road | termination_out_of_road | success_out_of_road | offset>5% | offset>10% | offset>15% | mean_fall | mean_reward |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ablation_no_velocity_token | 8 | 91.12% | 91.12% | 5.42% | 2.56% | 2.56% | 2.56% | 97.63% | 94.53% | 80.28% | 0.90% | 3.906567 |

## Delta vs `ablation_no_velocity_token`

| model | success_delta_pp | collision_delta_pp | out_of_road_delta_pp | reward_delta |
|---|---:|---:|---:|---:|

## Per-scenario success

| scenario | ablation_no_velocity_token |
|---:|---:|
| 1 | 90.18% |
| 2 | 81.34% |
| 3 | 92.49% |
| 4 | 94.64% |
| 5 | 90.52% |
| 6 | 87.32% |
| 7 | 100.00% |
| 8 | 92.49% |

## Per-scenario collision

| scenario | ablation_no_velocity_token |
|---:|---:|
| 1 | 9.81% |
| 2 | 16.86% |
| 3 | 4.24% |
| 4 | 5.26% |
| 5 | 2.96% |
| 6 | 0.00% |
| 7 | 0.00% |
| 8 | 4.24% |

## Data files

- Manifest: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260713_194540_exp4_ablation_original_ablation_no_velocity_token/eval_suite_manifest.csv`
- Raw results: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260713_194540_exp4_ablation_original_ablation_no_velocity_token/raw_eval_results.csv`
- Per-scenario summary: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260713_194540_exp4_ablation_original_ablation_no_velocity_token/per_scenario_summary.csv`
- Aggregate summary: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260713_194540_exp4_ablation_original_ablation_no_velocity_token/aggregate_summary.csv`
