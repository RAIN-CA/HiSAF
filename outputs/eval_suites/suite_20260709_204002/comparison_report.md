# HiSAF Cached Evaluation Suite Report

## Run configuration

- `labels=final8000,stageB_no_offroad_x4_latest`
- `baseline_label=final8000`
- `task=Isaac-HiSAF-Go2-Avoidance-MultiDynamic-VelHist-Direct-v0`
- `model_type=temporal_predictive_lstm_vel_token`
- `scenarios=1,2,3,4,5,6,7,8`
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
- `suite_root=/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260709_204002`
- `force=True`

## Aggregate comparison

| model | scenarios | mean_success | goal_reach_success | mean_collision | raw_out_of_road | termination_out_of_road | success_out_of_road | offset>5% | offset>10% | offset>15% | mean_fall | mean_reward |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| final8000 | 8 | 93.85% | 93.85% | 5.74% | 0.30% | 0.30% | 0.30% | 94.12% | 86.26% | 49.64% | 0.11% | 3.990830 |
| stageB_no_offroad_x4_latest | 8 | 53.95% | 53.95% | 6.60% | 37.97% | 37.97% | 37.97% | 99.98% | 99.95% | 99.86% | 1.52% | 0.381484 |

## Delta vs `final8000`

| model | success_delta_pp | collision_delta_pp | out_of_road_delta_pp | reward_delta |
|---|---:|---:|---:|---:|
| stageB_no_offroad_x4_latest | -39.91 | +0.86 | +37.67 | -3.609346 |

## Per-scenario success

| scenario | final8000 | stageB_no_offroad_x4_latest |
|---:|---:|---:|
| 1 | 83.45% | 57.76% |
| 2 | 91.09% | 46.95% |
| 3 | 94.07% | 58.43% |
| 4 | 94.43% | 59.95% |
| 5 | 93.72% | 57.18% |
| 6 | 100.00% | 34.39% |
| 7 | 100.00% | 58.49% |
| 8 | 94.07% | 58.43% |

## Per-scenario collision

| scenario | final8000 | stageB_no_offroad_x4_latest |
|---:|---:|---:|
| 1 | 16.53% | 0.00% |
| 2 | 7.45% | 16.99% |
| 3 | 5.48% | 3.78% |
| 4 | 4.81% | 0.00% |
| 5 | 6.15% | 7.86% |
| 6 | 0.00% | 20.40% |
| 7 | 0.00% | 0.00% |
| 8 | 5.48% | 3.78% |

## Data files

- Manifest: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260709_204002/eval_suite_manifest.csv`
- Raw results: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260709_204002/raw_eval_results.csv`
- Per-scenario summary: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260709_204002/per_scenario_summary.csv`
- Aggregate summary: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260709_204002/aggregate_summary.csv`
