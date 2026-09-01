# HiSAF Go2 Flat Bidirectional 2m/s Locomotion Prior

Status:
- Current preferred 2m/s locomotion prior.
- Trained successfully using policy-only transfer from the 1m/s best checkpoint.
- Manually ready for play verification.

Stored best checkpoint:
third_party/go2_locomotion/hisaf_go2_flat_bidirectional_2ms_best_model29600_20260623/checkpoints/best.pt

Original source checkpoint:
logs/rsl_rl/hisaf_go2_flat_locomotion_basic/2026-06-23_21-43-24_bidirectional_2ms_from_1ms_policy_only_4096env_20000iter/model_39998.pt

Source run:
logs/rsl_rl/hisaf_go2_flat_locomotion_basic/2026-06-23_21-43-24_bidirectional_2ms_from_1ms_policy_only_4096env_20000iter

Task:
Isaac-HiSAF-Go2-Flat-Locomotion-Basic-2ms-v0

Play task:
Isaac-HiSAF-Go2-Flat-Locomotion-Basic-2ms-Play-v0

Initialization:
- Loaded 1m/s bidirectional locomotion policy weights.
- Did NOT load 1m/s optimizer state.
- PPO optimizer was reset for 2m/s training.

Velocity command range:
- lin_vel_x = [-2.0, 2.0]
- lin_vel_y = [-0.8, 0.8]
- ang_vel_z = [-1.5, 1.5]

Observation:
- 48D official Go2 locomotion observation.

Action:
- 12D joint position action.

Why this replaces the old 2m/s prior:
- Old 2m/s run loaded optimizer state and later hit value-function overflow / invalid actor std.
- This policy-only run finished successfully.
