# HiSAF Go2 Flat Bidirectional 2m/s Locomotion Prior

Status:
- Locked and manually play-verified.
- This is the current preferred locomotion prior for agile movement.

Stored best checkpoint:
third_party/go2_locomotion/hisaf_go2_flat_bidirectional_2ms_best_model29600_20260623/checkpoints/best.pt

Original source checkpoint:
logs/rsl_rl/hisaf_go2_flat_locomotion_basic/2026-06-23_18-03-31_bidirectional_2ms_from_1ms_model19999_4096env_20000iter/model_29600.pt

Source run:
logs/rsl_rl/hisaf_go2_flat_locomotion_basic/2026-06-23_18-03-31_bidirectional_2ms_from_1ms_model19999_4096env_20000iter

Task:
Isaac-HiSAF-Go2-Flat-Locomotion-Basic-2ms-v0

Play task:
Isaac-HiSAF-Go2-Flat-Locomotion-Basic-2ms-Play-v0

Initialization:
- Continued from 1m/s bidirectional locomotion best checkpoint.

Velocity command range:
- lin_vel_x = [-2.0, 2.0]
- lin_vel_y = [-0.8, 0.8]
- ang_vel_z = [-1.5, 1.5]

Observation:
- 48D official Go2 locomotion observation.

Action:
- 12D joint position action.

Selection reason:
- Training became numerically unstable after around iteration 29640.
- Value function loss overflowed to inf.
- Then actor std became invalid:
  RuntimeError: normal expects all elements of std >= 0.0
- model_29600.pt was selected as the stable checkpoint before numerical overflow.
- The checkpoint has been manually played and accepted.

Relation to 1m/s prior:
- The 2m/s command range contains the 1m/s command range.
- In principle, this 2m/s prior can execute 1m/s-speed commands.
- Keep the 1m/s prior separately as a conservative/recovery locomotion policy.
