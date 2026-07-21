# HiSAF Cached Evaluation Suite Report

## Run configuration

- `labels=final8000`
- `baseline_label=final8000`
- `task=Isaac-HiSAF-Go2-Avoidance-MultiDynamic-VelHist-Direct-v0`
- `model_type=temporal_predictive_lstm_vel_token`
- `scenarios=9`
- `num_envs=16`
- `steps=80`
- `rounds=1`
- `success_road_tolerance_m=0.0`
- `success_multi_dynamic_road_tolerance_m=0.0`
- `success_ignore_out_of_road=0`
- `hard_road_tolerance_m=0.0`
- `multi_dynamic_hard_road_tolerance_m=0.0`
- `multi_dynamic_ignore_out_of_road_termination=1`
- `multi_dynamic_ignore_out_of_road_reward=1`
- `seed_base=42`
- `registry=configs/eval/stageb_model_registry.csv`
- `record_root=outputs/eval_records`
- `suite_root=/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260708_080244`
- `force=True`

## Aggregate comparison

| model | scenarios | mean_success | goal_reach_success | mean_collision | raw_out_of_road | termination_out_of_road | success_out_of_road | offset>5% | offset>10% | offset>15% | mean_fall | mean_reward |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| final8000 | 1 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 2.029944 |

## Delta vs `final8000`

| model | success_delta_pp | collision_delta_pp | out_of_road_delta_pp | reward_delta |
|---|---:|---:|---:|---:|

## Per-scenario success

| scenario | final8000 |
|---:|---:|
| 9 | 0.00% |

## Per-scenario collision

| scenario | final8000 |
|---:|---:|
| 9 | 0.00% |

## Data files

- Manifest: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260708_080244/eval_suite_manifest.csv`
- Raw results: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260708_080244/raw_eval_results.csv`
- Per-scenario summary: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260708_080244/per_scenario_summary.csv`
- Aggregate summary: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260708_080244/aggregate_summary.csv`
