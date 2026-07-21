# HiSAF Stage B vs Final Evaluation Report

## Run configuration

- `MODE=high`
- `TASK=Isaac-HiSAF-Go2-Avoidance-MultiDynamic-VelHist-Direct-v0`
- `MODEL_TYPE=temporal_predictive_lstm_vel_token`
- `SCENARIOS=1,2,3,4,5,6,7,8,9,10`
- `NUM_ENVS=2048`
- `EVAL_STEPS=1000`
- `ROUNDS=5`
- `SEED_BASE=42`
- `BASE_CKPT=logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt`
- `STAGEB_CKPT=logs/skrl/hisaf_go2_avoidance_direct/2026-07-06_03-29-55_ppo_torch_stageB_multidynamic2_basic_from_final_8000/checkpoints/best_agent.pt`

## Aggregate comparison

| checkpoint | scenarios | mean_success_across_scenarios | mean_collision_across_scenarios | mean_reward_across_scenarios |
|---|---:|---:|---:|---:|
| final8000 | 10 | 0.00% | 0.00% | 3.726706 |
| stageB8000 | 10 | 0.00% | 0.00% | 0.863283 |

## Overall delta

- Success delta, StageB - Final: **+0.00 pp**
- Collision delta, StageB - Final: **+0.00 pp**

## Per-scenario success comparison

| scenario | final_success_mean | final_success_std | stageB_success_mean | stageB_success_std | delta_pp | final_collision | stageB_collision |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.00% | 0.00% | 0.00% | 0.00% | +0.00 | 0.00% | 0.00% |
| 2 | 0.00% | 0.00% | 0.00% | 0.00% | +0.00 | 0.00% | 0.00% |
| 3 | 0.00% | 0.00% | 0.00% | 0.00% | +0.00 | 0.00% | 0.00% |
| 4 | 0.00% | 0.00% | 0.00% | 0.00% | +0.00 | 0.00% | 0.00% |
| 5 | 0.00% | 0.00% | 0.00% | 0.00% | +0.00 | 0.00% | 0.00% |
| 6 | 0.00% | 0.00% | 0.00% | 0.00% | +0.00 | 0.00% | 0.00% |
| 7 | 0.00% | 0.00% | 0.00% | 0.00% | +0.00 | 0.00% | 0.00% |
| 8 | 0.00% | 0.00% | 0.00% | 0.00% | +0.00 | 0.00% | 0.00% |
| 9 | 0.00% | 0.00% | 0.00% | 0.00% | +0.00 | 0.00% | 0.00% |
| 10 | 0.00% | 0.00% | 0.00% | 0.00% | +0.00 | 0.00% | 0.00% |

## Data files

- Raw per-run results: `outputs/eval_compare/stageb_vs_final_20260706_110136/raw_eval_results.csv`
- Per-scenario summary: `outputs/eval_compare/stageb_vs_final_20260706_110136/per_scenario_summary.csv`
- Aggregate summary: `outputs/eval_compare/stageb_vs_final_20260706_110136/aggregate_summary.csv`
- Eval run manifest: `outputs/eval_compare/stageb_vs_final_20260706_110136/eval_runs_manifest.csv`
