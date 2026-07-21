# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-MultiDynamic-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-08_08-03-39_ppo_torch_stageB_mixed_1to8_plus9x4_flexible_anchor_no_offroad_from_final_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Scenarios: `1, 2, 3, 4, 5, 6, 7, 8`

## Aggregate

- Mean reward across scenario means: `0.382938`
- Total done count: `84317`
- Success rate per done: `0.534400`
- Collision rate per done: `0.070093`
- Out-of-road rate per done: `0.378986`
- Fall rate per done: `0.016960`
- Timeout rate per done: `0.000071`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2.844848 | 10455 | 0.580870 | 0.000000 | 0.419130 | 0.000000 | 0.000000 |
| 2 | 2.546050 | 10673 | 0.463693 | 0.174646 | 0.356788 | 0.005434 | 0.000094 |
| 3 | 3.056908 | 10144 | 0.581822 | 0.036376 | 0.376873 | 0.005816 | 0.000000 |
| 4 | 2.867970 | 10408 | 0.600307 | 0.000000 | 0.399693 | 0.000000 | 0.000000 |
| 5 | 3.267543 | 9899 | 0.578240 | 0.080412 | 0.331448 | 0.010809 | 0.000202 |
| 6 | -1.830903 | 12133 | 0.345834 | 0.207039 | 0.352922 | 0.094536 | 0.000247 |
| 7 | -12.745824 | 10461 | 0.579772 | 0.000000 | 0.420228 | 0.000000 | 0.000000 |
| 8 | 3.056908 | 10144 | 0.581822 | 0.036376 | 0.376873 | 0.005816 | 0.000000 |
