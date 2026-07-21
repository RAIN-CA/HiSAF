# HiSAF Cached Evaluation Suite Report

## Run configuration

- `labels=final8000`
- `baseline_label=final8000`
- `task=Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0`
- `model_type=temporal_predictive_lstm_vel_token`
- `scenarios=1,2,3,4,5,6,7,8`
- `num_envs=2048`
- `steps=1000`
- `action_hold=4`
- `rounds=5`
- `success_road_tolerance_m=0.0`
- `success_multi_dynamic_road_tolerance_m=0.0`
- `success_ignore_out_of_road=0`
- `hard_road_tolerance_m=0.0`
- `multi_dynamic_hard_road_tolerance_m=0.0`
- `multi_dynamic_ignore_out_of_road_termination=0`
- `multi_dynamic_ignore_out_of_road_reward=0`
- `seed_base=42`
- `registry=configs/eval/stageb_model_registry.csv`
- `record_root=outputs/eval_records`
- `suite_root=/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260710_204719_exp3_action_hold_original_h4`
- `force=True`

## Aggregate comparison

| model | scenarios | mean_success | goal_reach_success | mean_collision | raw_out_of_road | termination_out_of_road | success_out_of_road | offset>5% | offset>10% | offset>15% | mean_fall | mean_reward |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| final8000 | 8 | 96.58% | 96.58% | 2.74% | 0.66% | 0.66% | 0.66% | 94.73% | 87.61% | 52.72% | 0.02% | 4.043047 |

## Delta vs `final8000`

| model | success_delta_pp | collision_delta_pp | out_of_road_delta_pp | reward_delta |
|---|---:|---:|---:|---:|

## Per-scenario success

| scenario | final8000 |
|---:|---:|
| 1 | 93.76% |
| 2 | 94.15% |
| 3 | 96.22% |
| 4 | 97.04% |
| 5 | 95.21% |
| 6 | 100.00% |
| 7 | 100.00% |
| 8 | 96.22% |

## Per-scenario collision

| scenario | final8000 |
|---:|---:|
| 1 | 6.23% |
| 2 | 4.65% |
| 3 | 2.75% |
| 4 | 0.86% |
| 5 | 4.71% |
| 6 | 0.00% |
| 7 | 0.00% |
| 8 | 2.75% |

## Data files

- Manifest: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260710_204719_exp3_action_hold_original_h4/eval_suite_manifest.csv`
- Raw results: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260710_204719_exp3_action_hold_original_h4/raw_eval_results.csv`
- Per-scenario summary: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260710_204719_exp3_action_hold_original_h4/per_scenario_summary.csv`
- Aggregate summary: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260710_204719_exp3_action_hold_original_h4/aggregate_summary.csv`
