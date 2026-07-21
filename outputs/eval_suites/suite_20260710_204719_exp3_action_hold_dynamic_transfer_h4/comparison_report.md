# HiSAF Cached Evaluation Suite Report

## Run configuration

- `labels=final8000`
- `baseline_label=final8000`
- `task=Isaac-HiSAF-Go2-Avoidance-DynamicTransfer-VelHist-Direct-v0`
- `model_type=temporal_predictive_lstm_vel_token`
- `scenarios=11,12,13,14`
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
- `suite_root=/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260710_204719_exp3_action_hold_dynamic_transfer_h4`
- `force=True`

## Aggregate comparison

| model | scenarios | mean_success | goal_reach_success | mean_collision | raw_out_of_road | termination_out_of_road | success_out_of_road | offset>5% | offset>10% | offset>15% | mean_fall | mean_reward |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| final8000 | 4 | 92.72% | 92.72% | 6.28% | 0.62% | 0.62% | 0.62% | 92.98% | 83.71% | 46.02% | 0.39% | 3.124240 |

## Delta vs `final8000`

| model | success_delta_pp | collision_delta_pp | out_of_road_delta_pp | reward_delta |
|---|---:|---:|---:|---:|

## Per-scenario success

| scenario | final8000 |
|---:|---:|
| 11 | 92.04% |
| 12 | 98.33% |
| 13 | 87.90% |
| 14 | 92.59% |

## Per-scenario collision

| scenario | final8000 |
|---:|---:|
| 11 | 6.88% |
| 12 | 1.65% |
| 13 | 10.60% |
| 14 | 5.98% |

## Data files

- Manifest: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260710_204719_exp3_action_hold_dynamic_transfer_h4/eval_suite_manifest.csv`
- Raw results: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260710_204719_exp3_action_hold_dynamic_transfer_h4/raw_eval_results.csv`
- Per-scenario summary: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260710_204719_exp3_action_hold_dynamic_transfer_h4/per_scenario_summary.csv`
- Aggregate summary: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260710_204719_exp3_action_hold_dynamic_transfer_h4/aggregate_summary.csv`
