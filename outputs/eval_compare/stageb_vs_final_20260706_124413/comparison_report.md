# HiSAF Stage B vs Final Evaluation Report

## Run configuration

- `MODE=high`
- `TASK=Isaac-HiSAF-Go2-Avoidance-MultiDynamic-VelHist-Direct-v0`
- `MODEL_TYPE=temporal_predictive_lstm_vel_token`
- `SCENARIOS=9`
- `NUM_ENVS=2048`
- `EVAL_STEPS=1000`
- `ROUNDS=5`
- `SEED_BASE=42`
- `BASE_CKPT=logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt`
- `STAGEB_CKPT=logs/skrl/hisaf_go2_avoidance_direct/2026-07-06_03-29-55_ppo_torch_stageB_multidynamic2_basic_from_final_8000/checkpoints/best_agent.pt`

## Aggregate comparison

| checkpoint | scenarios | mean_success_across_scenarios | mean_collision_across_scenarios | mean_reward_across_scenarios |
|---|---:|---:|---:|---:|
| final8000 | 1 | 71.41% | 27.26% | 2.827628 |
| stageB8000 | 1 | 88.82% | 4.53% | 3.076866 |

## Overall delta

- Success delta, StageB - Final: **+17.41 pp**
- Collision delta, StageB - Final: **-22.73 pp**

## Per-scenario success comparison

| scenario | final_success_mean | final_success_std | stageB_success_mean | stageB_success_std | delta_pp | final_collision | stageB_collision |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 9 | 71.41% | 0.58% | 88.82% | 0.37% | +17.41 | 27.26% | 4.53% |

## Data files

- Raw per-run results: `outputs/eval_compare/stageb_vs_final_20260706_124413/raw_eval_results.csv`
- Per-scenario summary: `outputs/eval_compare/stageb_vs_final_20260706_124413/per_scenario_summary.csv`
- Aggregate summary: `outputs/eval_compare/stageb_vs_final_20260706_124413/aggregate_summary.csv`
- Eval run manifest: `outputs/eval_compare/stageb_vs_final_20260706_124413/eval_runs_manifest.csv`
