# HiSAF Cached Evaluation Suite Report

## Run configuration

- `labels=final8000`
- `baseline_label=final8000`
- `task=Isaac-HiSAF-Go2-Avoidance-DynamicTransfer-VelHist-Direct-v0`
- `model_type=temporal_predictive_lstm_vel_token`
- `scenarios=11,12,13,14`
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
- `suite_root=/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260711_101907_exp4_ablation_dynamic_transfer_final8000`
- `force=True`

## Aggregate comparison

| model | scenarios | mean_success | goal_reach_success | mean_collision | raw_out_of_road | termination_out_of_road | success_out_of_road | offset>5% | offset>10% | offset>15% | mean_fall | mean_reward |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| final8000 | 4 | 93.02% | 93.02% | 6.59% | 0.00% | 0.00% | 0.00% | 88.79% | 74.96% | 37.04% | 0.39% | 2.941897 |

## Delta vs `final8000`

| model | success_delta_pp | collision_delta_pp | out_of_road_delta_pp | reward_delta |
|---|---:|---:|---:|---:|

## Per-scenario success

| scenario | final8000 |
|---:|---:|
| 11 | 90.62% |
| 12 | 95.52% |
| 13 | 92.19% |
| 14 | 93.75% |

## Per-scenario collision

| scenario | final8000 |
|---:|---:|
| 11 | 7.81% |
| 12 | 4.48% |
| 13 | 7.81% |
| 14 | 6.25% |

## Data files

- Manifest: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260711_101907_exp4_ablation_dynamic_transfer_final8000/eval_suite_manifest.csv`
- Raw results: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260711_101907_exp4_ablation_dynamic_transfer_final8000/raw_eval_results.csv`
- Per-scenario summary: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260711_101907_exp4_ablation_dynamic_transfer_final8000/per_scenario_summary.csv`
- Aggregate summary: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260711_101907_exp4_ablation_dynamic_transfer_final8000/aggregate_summary.csv`
