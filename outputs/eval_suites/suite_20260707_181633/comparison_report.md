# HiSAF Cached Evaluation Suite Report

## Run configuration

- `labels=final8000,stageB_flexible_x4`
- `baseline_label=final8000`
- `task=Isaac-HiSAF-Go2-Avoidance-MultiDynamic-VelHist-Direct-v0`
- `model_type=temporal_predictive_lstm_vel_token`
- `scenarios=9`
- `num_envs=64`
- `steps=300`
- `rounds=1`
- `success_road_tolerance_m=0.0`
- `success_multi_dynamic_road_tolerance_m=0.75`
- `success_ignore_out_of_road=0`
- `seed_base=42`
- `registry=configs/eval/stageb_model_registry.csv`
- `record_root=outputs/eval_records`
- `suite_root=/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260707_181633`
- `force=True`

## Aggregate comparison

| model | scenarios | mean_success | mean_collision | mean_out_of_road | mean_fall | mean_reward |
|---|---:|---:|---:|---:|---:|---:|
| final8000 | 1 | 70.31% | 28.12% | 1.56% | 0.00% | 2.640366 |
| stageB_flexible_x4 | 1 | 76.12% | 7.46% | 16.42% | 0.00% | 2.706460 |

## Delta vs `final8000`

| model | success_delta_pp | collision_delta_pp | out_of_road_delta_pp | reward_delta |
|---|---:|---:|---:|---:|
| stageB_flexible_x4 | +5.81 | -20.66 | +14.86 | +0.066094 |

## Per-scenario success

| scenario | final8000 | stageB_flexible_x4 |
|---:|---:|---:|
| 9 | 70.31% | 76.12% |

## Per-scenario collision

| scenario | final8000 | stageB_flexible_x4 |
|---:|---:|---:|
| 9 | 28.12% | 7.46% |

## Data files

- Manifest: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260707_181633/eval_suite_manifest.csv`
- Raw results: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260707_181633/raw_eval_results.csv`
- Per-scenario summary: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260707_181633/per_scenario_summary.csv`
- Aggregate summary: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260707_181633/aggregate_summary.csv`
