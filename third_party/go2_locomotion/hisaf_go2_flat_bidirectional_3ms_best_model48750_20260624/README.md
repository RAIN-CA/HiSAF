# HiSAF Go2 Flat Bidirectional 3m/s Locomotion Prior

Status:
- Current accepted 3m/s locomotion prior.
- Manually play-verified using:
  bash play_loco.sh 3

Stored best checkpoint:
third_party/go2_locomotion/hisaf_go2_flat_bidirectional_3ms_best_model48750_20260624/checkpoints/best.pt

Original source checkpoint:
logs/rsl_rl/hisaf_go2_flat_locomotion_basic/2026-06-24_01-33-05_bidirectional_3ms_from_current_2ms_policy_only_4096env_20000iter/model_48750.pt

Source run:
logs/rsl_rl/hisaf_go2_flat_locomotion_basic/2026-06-24_01-33-05_bidirectional_3ms_from_current_2ms_policy_only_4096env_20000iter

Task:
Isaac-HiSAF-Go2-Flat-Locomotion-Basic-3ms-v0

Play task:
Isaac-HiSAF-Go2-Flat-Locomotion-Basic-3ms-Play-v0

Initialization:
- Loaded current 2m/s bidirectional locomotion policy weights.
- Did NOT load optimizer state.
- PPO optimizer was reset for 3m/s training.

Velocity command range:
- lin_vel_x = [-3.0, 3.0]
- lin_vel_y = [-1.0, 1.0]
- ang_vel_z = [-2.0, 2.0]

Observation:
- 48D official Go2 locomotion observation.

Action:
- 12D joint position action.

Selection reason:
- 3m/s training became numerically unstable after around iteration 48758.
- value_function_loss later overflowed to inf.
- model_48750.pt was selected as the stable checkpoint before value loss explosion.
- This checkpoint was manually played and accepted.
