# HiSAF Cached Evaluation Suite Report

## Run configuration

- `labels=final8000`
- `baseline_label=final8000`
- `task=Isaac-HiSAF-Go2-Avoidance-DynamicTransfer-VelHist-Direct-v0`
- `model_type=temporal_predictive_lstm_vel_token`
- `scenarios=11,12,13,14`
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
- `suite_root=/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260713_exp4_full_dynamic_transfer_configaware_2048env_v3_exp4_ablation_dynamic_transfer_final8000`
- `force=True`

## Aggregate comparison

| model | scenarios | mean_success | goal_reach_success | mean_collision | raw_out_of_road | termination_out_of_road | success_out_of_road | offset>5% | offset>10% | offset>15% | mean_fall | mean_reward |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| final8000 | 4 | 92.39% | 92.39% | 6.60% | 0.65% | 0.65% | 0.65% | 93.17% | 83.70% | 45.48% | 0.36% | 3.130188 |

## Delta vs `final8000`

| model | success_delta_pp | collision_delta_pp | out_of_road_delta_pp | reward_delta |
|---|---:|---:|---:|---:|

## Per-scenario success

| scenario | final8000 |
|---:|---:|
| 11 | 91.64% |
| 12 | 98.69% |
| 13 | 87.51% |
| 14 | 91.71% |

## Per-scenario collision

| scenario | final8000 |
|---:|---:|
| 11 | 7.06% |
| 12 | 1.31% |
| 13 | 11.08% |
| 14 | 6.96% |

## Data files

- Manifest: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260713_exp4_full_dynamic_transfer_configaware_2048env_v3_exp4_ablation_dynamic_transfer_final8000/eval_suite_manifest.csv`
- Raw results: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260713_exp4_full_dynamic_transfer_configaware_2048env_v3_exp4_ablation_dynamic_transfer_final8000/raw_eval_results.csv`
- Per-scenario summary: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260713_exp4_full_dynamic_transfer_configaware_2048env_v3_exp4_ablation_dynamic_transfer_final8000/per_scenario_summary.csv`
- Aggregate summary: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260713_exp4_full_dynamic_transfer_configaware_2048env_v3_exp4_ablation_dynamic_transfer_final8000/aggregate_summary.csv`
