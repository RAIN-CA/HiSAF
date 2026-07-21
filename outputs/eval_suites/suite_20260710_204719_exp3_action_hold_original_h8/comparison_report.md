# HiSAF Cached Evaluation Suite Report

## Run configuration

- `labels=final8000`
- `baseline_label=final8000`
- `task=Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0`
- `model_type=temporal_predictive_lstm_vel_token`
- `scenarios=1,2,3,4,5,6,7,8`
- `num_envs=2048`
- `steps=1000`
- `action_hold=8`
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
- `suite_root=/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260710_204719_exp3_action_hold_original_h8`
- `force=True`

## Aggregate comparison

| model | scenarios | mean_success | goal_reach_success | mean_collision | raw_out_of_road | termination_out_of_road | success_out_of_road | offset>5% | offset>10% | offset>15% | mean_fall | mean_reward |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| final8000 | 8 | 96.11% | 96.11% | 2.89% | 0.94% | 0.94% | 0.94% | 94.80% | 87.54% | 52.83% | 0.07% | 3.988414 |

## Delta vs `final8000`

| model | success_delta_pp | collision_delta_pp | out_of_road_delta_pp | reward_delta |
|---|---:|---:|---:|---:|

## Per-scenario success

| scenario | final8000 |
|---:|---:|
| 1 | 93.78% |
| 2 | 93.73% |
| 3 | 95.27% |
| 4 | 95.79% |
| 5 | 95.05% |
| 6 | 100.00% |
| 7 | 100.00% |
| 8 | 95.27% |

## Per-scenario collision

| scenario | final8000 |
|---:|---:|
| 1 | 6.20% |
| 2 | 4.39% |
| 3 | 3.13% |
| 4 | 1.40% |
| 5 | 4.85% |
| 6 | 0.00% |
| 7 | 0.00% |
| 8 | 3.13% |

## Data files

- Manifest: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260710_204719_exp3_action_hold_original_h8/eval_suite_manifest.csv`
- Raw results: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260710_204719_exp3_action_hold_original_h8/raw_eval_results.csv`
- Per-scenario summary: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260710_204719_exp3_action_hold_original_h8/per_scenario_summary.csv`
- Aggregate summary: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260710_204719_exp3_action_hold_original_h8/aggregate_summary.csv`
