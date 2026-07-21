# HiSAF Cached Evaluation Suite Report

## Run configuration

- `labels=final8000,stageB_flexible_x4`
- `baseline_label=final8000`
- `task=Isaac-HiSAF-Go2-Avoidance-MultiDynamic-VelHist-Direct-v0`
- `model_type=temporal_predictive_lstm_vel_token`
- `scenarios=9,10`
- `num_envs=2048`
- `steps=1000`
- `rounds=5`
- `seed_base=42`
- `registry=configs/eval/stageb_model_registry.csv`
- `record_root=outputs/eval_records`
- `suite_root=/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260707_150245`
- `force=False`

## Aggregate comparison

| model | scenarios | mean_success | mean_collision | mean_out_of_road | mean_fall | mean_reward |
|---|---:|---:|---:|---:|---:|---:|
| final8000 | 2 | 62.50% | 35.23% | 1.61% | 0.66% | 2.672328 |
| stageB_flexible_x4 | 2 | 68.65% | 11.94% | 18.89% | 0.56% | 2.849143 |

## Delta vs `final8000`

| model | success_delta_pp | collision_delta_pp | out_of_road_delta_pp | reward_delta |
|---|---:|---:|---:|---:|
| stageB_flexible_x4 | +6.15 | -23.28 | +17.28 | +0.176815 |

## Per-scenario success

| scenario | final8000 | stageB_flexible_x4 |
|---:|---:|---:|
| 9 | 71.45% | 74.07% |
| 10 | 53.55% | 63.24% |

## Per-scenario collision

| scenario | final8000 | stageB_flexible_x4 |
|---:|---:|---:|
| 9 | 26.89% | 7.41% |
| 10 | 43.56% | 16.47% |

## Data files

- Manifest: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260707_150245/eval_suite_manifest.csv`
- Raw results: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260707_150245/raw_eval_results.csv`
- Per-scenario summary: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260707_150245/per_scenario_summary.csv`
- Aggregate summary: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260707_150245/aggregate_summary.csv`
