# HiSAF Stage B vs Final Evaluation Report

## Run configuration

- `MODE=high`
- `TASK=Isaac-HiSAF-Go2-Avoidance-MultiDynamic-VelHist-Direct-v0`
- `MODEL_TYPE=temporal_predictive_lstm_vel_token`
- `SCENARIOS=9,10`
- `NUM_ENVS=2048`
- `EVAL_STEPS=1000`
- `ROUNDS=5`
- `SEED_BASE=42`
- `BASE_CKPT=logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt`
- `STAGEB_CKPT=logs/skrl/hisaf_go2_avoidance_direct/2026-07-06_15-44-49_ppo_torch_stageB_mixed_1to8_plus9x2_randgap_basic_from_final_8000/checkpoints/best_agent.pt`

## Aggregate comparison

| checkpoint | scenarios | mean_success_across_scenarios | mean_collision_across_scenarios | mean_reward_across_scenarios |
|---|---:|---:|---:|---:|
| final8000 | 2 | 62.50% | 35.23% | 2.672328 |
| stageB8000 | 2 | 62.14% | 20.80% | 2.564138 |

## Overall delta

- Success delta, StageB - Final: **-0.36 pp**
- Collision delta, StageB - Final: **-14.43 pp**

## Per-scenario success comparison

| scenario | final_success_mean | final_success_std | stageB_success_mean | stageB_success_std | delta_pp | final_collision | stageB_collision |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 9 | 71.45% | 0.26% | 67.73% | 0.29% | -3.72 | 26.89% | 15.13% |
| 10 | 53.55% | 0.43% | 56.55% | 0.40% | +3.00 | 43.56% | 26.46% |

## Data files

- Raw per-run results: `outputs/eval_compare/stageb_vs_final_20260706_231623/raw_eval_results.csv`
- Per-scenario summary: `outputs/eval_compare/stageb_vs_final_20260706_231623/per_scenario_summary.csv`
- Aggregate summary: `outputs/eval_compare/stageb_vs_final_20260706_231623/aggregate_summary.csv`
- Eval run manifest: `outputs/eval_compare/stageb_vs_final_20260706_231623/eval_runs_manifest.csv`
