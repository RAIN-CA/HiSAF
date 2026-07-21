# HiSAF Cached Evaluation Suite Report

## Run configuration

- `labels=ablation_configurable_full`
- `baseline_label=ablation_configurable_full`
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
- `suite_root=/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260713_194540_exp4_ablation_original_ablation_configurable_full`
- `force=True`

## Aggregate comparison

| model | scenarios | mean_success | goal_reach_success | mean_collision | raw_out_of_road | termination_out_of_road | success_out_of_road | offset>5% | offset>10% | offset>15% | mean_fall | mean_reward |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ablation_configurable_full | 8 | 96.60% | 96.60% | 2.76% | 0.61% | 0.61% | 0.61% | 94.69% | 87.45% | 52.21% | 0.03% | 4.069073 |

## Delta vs `ablation_configurable_full`

| model | success_delta_pp | collision_delta_pp | out_of_road_delta_pp | reward_delta |
|---|---:|---:|---:|---:|

## Per-scenario success

| scenario | ablation_configurable_full |
|---:|---:|
| 1 | 93.25% |
| 2 | 94.82% |
| 3 | 96.16% |
| 4 | 96.72% |
| 5 | 95.67% |
| 6 | 100.00% |
| 7 | 100.00% |
| 8 | 96.16% |

## Per-scenario collision

| scenario | ablation_configurable_full |
|---:|---:|
| 1 | 6.75% |
| 2 | 4.64% |
| 3 | 2.68% |
| 4 | 1.11% |
| 5 | 4.25% |
| 6 | 0.00% |
| 7 | 0.00% |
| 8 | 2.68% |

## Data files

- Manifest: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260713_194540_exp4_ablation_original_ablation_configurable_full/eval_suite_manifest.csv`
- Raw results: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260713_194540_exp4_ablation_original_ablation_configurable_full/raw_eval_results.csv`
- Per-scenario summary: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260713_194540_exp4_ablation_original_ablation_configurable_full/per_scenario_summary.csv`
- Aggregate summary: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260713_194540_exp4_ablation_original_ablation_configurable_full/aggregate_summary.csv`
