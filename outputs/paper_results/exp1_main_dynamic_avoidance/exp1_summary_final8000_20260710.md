# Exp. 1 Main Dynamic Avoidance Summary

- suite: `outputs/eval_suites/suite_20260710_145017_exp1_main_dynamic_avoidance`
- labels: `final8000`
- scenarios: `1,2,3,4,5,6,7,8`
- num_envs: `2048`
- steps: `1000`
- rounds: `5`

## Aggregate key metrics

| model | success | goal_reach | collision | raw_offroad | termination_offroad | fall | near_danger | danger_zone | reward |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| final8000 | 96.56% | 96.56% | 2.79% | 0.61% | 0.61% | 0.03% |  |  | 4.067186718221265 |

## Per-scenario file

- `outputs/eval_suites/suite_20260710_145017_exp1_main_dynamic_avoidance/per_scenario_summary.csv`

## Interpretation anchor

- Exp. 1 is the baseline table for the original dynamic avoidance task.
- Later DynamicTransfer, action-hold, and temporal-degradation results should be compared against this table.
- If an ablation checkpoint is missing, train it first or treat it as pending rather than forcing a failed eval.
