# HiSAF Cached Evaluation Suite Report

## Run configuration

- `labels=final8000,stageB_no_offroad_x4_latest`
- `baseline_label=final8000`
- `task=Isaac-HiSAF-Go2-Avoidance-MultiDynamic-VelHist-Direct-v0`
- `model_type=temporal_predictive_lstm_vel_token`
- `scenarios=9,10`
- `num_envs=2048`
- `steps=1000`
- `rounds=5`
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
- `suite_root=/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260709_185408`
- `force=True`

## Aggregate comparison

| model | scenarios | mean_success | goal_reach_success | mean_collision | raw_out_of_road | termination_out_of_road | success_out_of_road | offset>5% | offset>10% | offset>15% | mean_fall | mean_reward |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| final8000 | 2 | 63.72% | 63.72% | 35.51% | 0.37% | 0.00% | 0.37% | 90.69% | 79.64% | 54.85% | 0.73% | 2.580906 |
| stageB_no_offroad_x4_latest | 2 | 81.44% | 81.44% | 15.79% | 4.27% | 0.00% | 4.27% | 99.99% | 99.99% | 99.97% | 2.75% | 1.507615 |

## Delta vs `final8000`

| model | success_delta_pp | collision_delta_pp | out_of_road_delta_pp | reward_delta |
|---|---:|---:|---:|---:|
| stageB_no_offroad_x4_latest | +17.72 | -19.72 | +3.90 | -1.073291 |

## Per-scenario success

| scenario | final8000 | stageB_no_offroad_x4_latest |
|---:|---:|---:|
| 9 | 72.31% | 86.26% |
| 10 | 55.13% | 76.63% |

## Per-scenario collision

| scenario | final8000 | stageB_no_offroad_x4_latest |
|---:|---:|---:|
| 9 | 27.13% | 11.39% |
| 10 | 43.90% | 20.20% |

## Data files

- Manifest: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260709_185408/eval_suite_manifest.csv`
- Raw results: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260709_185408/raw_eval_results.csv`
- Per-scenario summary: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260709_185408/per_scenario_summary.csv`
- Aggregate summary: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260709_185408/aggregate_summary.csv`
