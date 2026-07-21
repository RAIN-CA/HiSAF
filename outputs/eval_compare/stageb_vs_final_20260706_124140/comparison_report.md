# HiSAF Stage B vs Final Evaluation Report

## Run configuration

- `MODE=smoke`
- `TASK=Isaac-HiSAF-Go2-Avoidance-MultiDynamic-VelHist-Direct-v0`
- `MODEL_TYPE=temporal_predictive_lstm_vel_token`
- `SCENARIOS=9`
- `NUM_ENVS=64`
- `EVAL_STEPS=300`
- `ROUNDS=1`
- `SEED_BASE=42`
- `BASE_CKPT=logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt`
- `STAGEB_CKPT=logs/skrl/hisaf_go2_avoidance_direct/2026-07-06_03-29-55_ppo_torch_stageB_multidynamic2_basic_from_final_8000/checkpoints/best_agent.pt`

## Aggregate comparison

| checkpoint | scenarios | mean_success_across_scenarios | mean_collision_across_scenarios | mean_reward_across_scenarios |
|---|---:|---:|---:|---:|
| final8000 | 1 | 68.66% | 28.36% | 2.647226 |
| stageB8000 | 1 | 87.50% | 6.25% | 2.815443 |

## Overall delta

- Success delta, StageB - Final: **+18.84 pp**
- Collision delta, StageB - Final: **-22.11 pp**

## Per-scenario success comparison

| scenario | final_success_mean | final_success_std | stageB_success_mean | stageB_success_std | delta_pp | final_collision | stageB_collision |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 9 | 68.66% | 0.00% | 87.50% | 0.00% | +18.84 | 28.36% | 6.25% |

## Data files

- Raw per-run results: `outputs/eval_compare/stageb_vs_final_20260706_124140/raw_eval_results.csv`
- Per-scenario summary: `outputs/eval_compare/stageb_vs_final_20260706_124140/per_scenario_summary.csv`
- Aggregate summary: `outputs/eval_compare/stageb_vs_final_20260706_124140/aggregate_summary.csv`
- Eval run manifest: `outputs/eval_compare/stageb_vs_final_20260706_124140/eval_runs_manifest.csv`
