# HiSAF Cached Evaluation Suite Report

## Run configuration

- `labels=ablation_no_goal_cross_attn_decoder`
- `baseline_label=ablation_no_goal_cross_attn_decoder`
- `task=Isaac-HiSAF-Go2-Avoidance-DynamicTransfer-VelHist-Direct-v0`
- `model_type=temporal_predictive_lstm_configurable`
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
- `suite_root=/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260713_exp4_full_dynamic_transfer_configaware_2048env_v3_exp4_ablation_dynamic_transfer_ablation_no_goal_cross_attn_decoder`
- `force=True`

## Aggregate comparison

| model | scenarios | mean_success | goal_reach_success | mean_collision | raw_out_of_road | termination_out_of_road | success_out_of_road | offset>5% | offset>10% | offset>15% | mean_fall | mean_reward |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ablation_no_goal_cross_attn_decoder | 4 | 91.90% | 91.90% | 6.69% | 0.51% | 0.51% | 0.51% | 88.67% | 77.67% | 30.05% | 0.90% | 3.294601 |

## Delta vs `ablation_no_goal_cross_attn_decoder`

| model | success_delta_pp | collision_delta_pp | out_of_road_delta_pp | reward_delta |
|---|---:|---:|---:|---:|

## Per-scenario success

| scenario | ablation_no_goal_cross_attn_decoder |
|---:|---:|
| 11 | 86.04% |
| 12 | 98.43% |
| 13 | 85.85% |
| 14 | 97.27% |

## Per-scenario collision

| scenario | ablation_no_goal_cross_attn_decoder |
|---:|---:|
| 11 | 11.81% |
| 12 | 0.58% |
| 13 | 12.55% |
| 14 | 1.83% |

## Data files

- Manifest: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260713_exp4_full_dynamic_transfer_configaware_2048env_v3_exp4_ablation_dynamic_transfer_ablation_no_goal_cross_attn_decoder/eval_suite_manifest.csv`
- Raw results: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260713_exp4_full_dynamic_transfer_configaware_2048env_v3_exp4_ablation_dynamic_transfer_ablation_no_goal_cross_attn_decoder/raw_eval_results.csv`
- Per-scenario summary: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260713_exp4_full_dynamic_transfer_configaware_2048env_v3_exp4_ablation_dynamic_transfer_ablation_no_goal_cross_attn_decoder/per_scenario_summary.csv`
- Aggregate summary: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260713_exp4_full_dynamic_transfer_configaware_2048env_v3_exp4_ablation_dynamic_transfer_ablation_no_goal_cross_attn_decoder/aggregate_summary.csv`
