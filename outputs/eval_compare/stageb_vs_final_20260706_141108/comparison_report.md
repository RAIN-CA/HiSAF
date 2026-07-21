# HiSAF Stage B vs Final Evaluation Report

## Run configuration

- `MODE=high`
- `TASK=Isaac-HiSAF-Go2-Avoidance-MultiDynamic-VelHist-Direct-v0`
- `MODEL_TYPE=temporal_predictive_lstm_vel_token`
- `SCENARIOS=1,2,3,4,5,6,7,8`
- `NUM_ENVS=2048`
- `EVAL_STEPS=1000`
- `ROUNDS=5`
- `SEED_BASE=42`
- `BASE_CKPT=logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt`
- `STAGEB_CKPT=logs/skrl/hisaf_go2_avoidance_direct/2026-07-06_03-29-55_ppo_torch_stageB_multidynamic2_basic_from_final_8000/checkpoints/best_agent.pt`

## Aggregate comparison

| checkpoint | scenarios | mean_success_across_scenarios | mean_collision_across_scenarios | mean_reward_across_scenarios |
|---|---:|---:|---:|---:|
| final8000 | 8 | 93.85% | 5.74% | 3.990830 |
| stageB8000 | 8 | 69.55% | 15.12% | 0.332700 |

## Overall delta

- Success delta, StageB - Final: **-24.31 pp**
- Collision delta, StageB - Final: **+9.38 pp**

## Per-scenario success comparison

| scenario | final_success_mean | final_success_std | stageB_success_mean | stageB_success_std | delta_pp | final_collision | stageB_collision |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 83.45% | 0.47% | 59.65% | 0.56% | -23.80 | 16.53% | 37.61% |
| 2 | 91.09% | 0.30% | 55.53% | 0.79% | -35.56 | 7.45% | 32.09% |
| 3 | 94.07% | 0.08% | 82.39% | 0.29% | -11.69 | 5.48% | 1.44% |
| 4 | 94.43% | 0.16% | 91.43% | 0.46% | -3.00 | 4.81% | 1.30% |
| 5 | 93.72% | 0.16% | 72.19% | 0.47% | -21.53 | 6.15% | 1.60% |
| 6 | 100.00% | 0.00% | 38.87% | 0.40% | -61.13 | 0.00% | 45.45% |
| 7 | 100.00% | 0.00% | 73.92% | 0.45% | -26.08 | 0.00% | 0.00% |
| 8 | 94.07% | 0.08% | 82.39% | 0.29% | -11.69 | 5.48% | 1.44% |

## Data files

- Raw per-run results: `outputs/eval_compare/stageb_vs_final_20260706_141108/raw_eval_results.csv`
- Per-scenario summary: `outputs/eval_compare/stageb_vs_final_20260706_141108/per_scenario_summary.csv`
- Aggregate summary: `outputs/eval_compare/stageb_vs_final_20260706_141108/aggregate_summary.csv`
- Eval run manifest: `outputs/eval_compare/stageb_vs_final_20260706_141108/eval_runs_manifest.csv`
