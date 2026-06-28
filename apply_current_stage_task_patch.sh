#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf

ENV_FILE="source/hisaf/hisaf/tasks/direct/go2_avoidance/go2_avoidance_env.py"
REWARD_FILE="source/hisaf/hisaf/tasks/direct/go2_avoidance/go2_avoidance_basic_reward.py"
LOCO_FILE="source/hisaf/hisaf/locomotion/go2_locomotion_adapter.py"
LOCO_INIT="source/hisaf/hisaf/locomotion/__init__.py"

STAMP="$(date +%Y%m%d_%H%M%S)"
mkdir -p tmp/patch_backups/current_stage_${STAMP}

cp -av "$ENV_FILE" "tmp/patch_backups/current_stage_${STAMP}/go2_avoidance_env.py.bak"
cp -av "$LOCO_FILE" "tmp/patch_backups/current_stage_${STAMP}/go2_locomotion_adapter.py.bak"
cp -av "$LOCO_INIT" "tmp/patch_backups/current_stage_${STAMP}/locomotion___init__.py.bak"

echo "============================================================"
echo "[HiSAF] Applying current-stage task patch"
echo "backup_dir=tmp/patch_backups/current_stage_${STAMP}"
echo "============================================================"

# ------------------------------------------------------------------
# 1. Add RSL-RL checkpoint locomotion adapter.
# ------------------------------------------------------------------
python - <<'PY'
from pathlib import Path

p = Path("source/hisaf/hisaf/locomotion/go2_locomotion_adapter.py")
text = p.read_text()

if "class RslRlGo2FlatLocomotion" not in text:
    insert = r'''

class RslRlGo2FlatLocomotion:
    """Batch inference wrapper for RSL-RL Go2 flat locomotion checkpoints.

    This allows the DirectRLEnv avoidance task to use the trained HiSAF
    1ms/2ms/3ms locomotion priors saved as RSL-RL checkpoints, e.g.:

        third_party/go2_locomotion/.../checkpoints/best.pt

    Expected policy:
        observation: 48D official Go2 flat locomotion observation
        action:      12D normalized joint position target
    """

    def __init__(self, policy_path: str | Path, device: str):
        self.policy_path = Path(policy_path).expanduser()
        self.device = device

        if not self.policy_path.exists():
            raise FileNotFoundError(f"Go2 RSL-RL locomotion checkpoint not found: {self.policy_path}")

        try:
            from rsl_rl.modules import ActorCritic
        except Exception as exc:
            raise RuntimeError("Failed to import rsl_rl.modules.ActorCritic") from exc

        self.policy = ActorCritic(
            num_actor_obs=48,
            num_critic_obs=48,
            num_actions=12,
            actor_hidden_dims=[128, 128, 128],
            critic_hidden_dims=[128, 128, 128],
            activation="elu",
            init_noise_std=1.0,
            noise_std_type="scalar",
        ).to(device)

        checkpoint = torch.load(str(self.policy_path), map_location=device, weights_only=False)
        if isinstance(checkpoint, dict):
            state_dict = (
                checkpoint.get("model_state_dict")
                or checkpoint.get("actor_critic_state_dict")
                or checkpoint.get("policy_state_dict")
                or checkpoint
            )
        else:
            state_dict = checkpoint

        missing, unexpected = self.policy.load_state_dict(state_dict, strict=False)
        self.policy.eval()

        print(f"[HiSAF] Loaded Go2 RSL-RL locomotion checkpoint: {self.policy_path}")
        if missing:
            print(f"[HiSAF][WARN] RSL-RL locomotion missing keys: {missing[:10]}")
        if unexpected:
            print(f"[HiSAF][WARN] RSL-RL locomotion unexpected keys: {unexpected[:10]}")

    def reset(self, env_ids=None):
        pass

    @torch.no_grad()
    def act(self, robot, locomotion_command_b: torch.Tensor, last_action: torch.Tensor) -> torch.Tensor:
        obs = build_isaaclab_go2_flat_obs(robot, locomotion_command_b, last_action)

        if hasattr(self.policy, "act_inference"):
            action = self.policy.act_inference(obs)
        elif hasattr(self.policy, "actor"):
            action = self.policy.actor(obs)
        else:
            action = self.policy.act(obs)

        if isinstance(action, (tuple, list)):
            action = action[0]
        return torch.clamp(action, -1.0, 1.0)
'''
    text = text.rstrip() + "\n" + insert + "\n"

p.write_text(text)
print("[OK] patched locomotion adapter")
PY

python - <<'PY'
from pathlib import Path

p = Path("source/hisaf/hisaf/locomotion/__init__.py")
text = p.read_text()

if "RslRlGo2FlatLocomotion" not in text:
    text = text.replace(
        "IsaacLabOfficialGo2FlatLocomotion,\n",
        "IsaacLabOfficialGo2FlatLocomotion,\n    RslRlGo2FlatLocomotion,\n",
    )
    text = text.replace(
        '"IsaacLabOfficialGo2FlatLocomotion",\n',
        '"IsaacLabOfficialGo2FlatLocomotion",\n    "RslRlGo2FlatLocomotion",\n',
    )

p.write_text(text)
print("[OK] patched locomotion __init__")
PY

# ------------------------------------------------------------------
# 2. Add independent basic ABS-style reward file.
# ------------------------------------------------------------------
cat > "$REWARD_FILE" <<'PY'
from __future__ import annotations

import torch


def compute_basic_abs_reward(env) -> torch.Tensor:
    """Basic ABS-style reward for current HiSAF stage.

    This intentionally disables the previous state-splitting / dynamic-hazard /
    recenter / directional-avoidance shaping terms.

    Kept terms:
        - dense progress toward goal
        - dense goal-distance reduction
        - small time penalty
        - obstacle proximity / collision penalty
        - off-road penalty
        - fall penalty
        - terminal goal bonus
        - mild goal-distance cost

    This is meant as a cleaner reward baseline for the 5-step predictive
    transformer stage.
    """

    cfg = env.cfg
    root_pos = env.robot.data.root_pos_w

    env._compute_goal_command()

    to_goal_w = env.goal_pos_w[:, :2] - root_pos[:, :2]
    goal_dist = torch.norm(to_goal_w, dim=-1).clamp_min(1.0e-6)

    movement = root_pos[:, :2] - env.last_robot_pos_w[:, :2]
    progress = torch.sum(movement * env.command_dir_w, dim=-1)
    goal_dist_delta = env.prev_goal_dist - goal_dist

    env.last_robot_pos_w[:] = root_pos
    env.prev_goal_dist[:] = goal_dist
    env.progress_buf += progress

    dist_to_obstacle = torch.norm((env.obstacle_pos_w - root_pos)[:, :2], dim=-1)
    is_baseline = env.scenario_ids == 0
    obstacle_considered = (~is_baseline) & env.obstacle_active

    logical_radius = env.obstacle_radius_buf
    collision_distance = logical_radius + float(cfg.robot_safe_radius) * 0.5
    collision = obstacle_considered & (dist_to_obstacle < collision_distance)

    safe_dist = logical_radius + float(cfg.safety_margin) + float(cfg.robot_safe_radius) + 0.30
    proximity_penalty = torch.clamp(safe_dist - dist_to_obstacle, min=0.0) / safe_dist.clamp_min(1.0e-6)
    proximity_penalty = proximity_penalty * obstacle_considered.float()

    local_y = root_pos[:, 1] - env.scene.env_origins[:, 1]
    out_of_road = torch.abs(local_y) > float(cfg.road_width) * 0.5

    fall_down = root_pos[:, 2] < float(cfg.fall_height_threshold)
    reached_goal = goal_dist < float(cfg.reached_goal_radius)

    reward = (
        float(cfg.reward_progress_weight) * progress
        + float(cfg.reward_goal_distance_delta_weight) * goal_dist_delta
        - float(cfg.reward_goal_distance_weight) * (goal_dist / max(float(cfg.goal_x), 1.0))
        - float(cfg.reward_time_penalty)
        - float(cfg.reward_proximity_weight) * proximity_penalty
        - float(cfg.reward_collision_weight) * collision.float()
        - float(cfg.reward_out_of_road_weight) * out_of_road.float()
        - float(cfg.reward_fall_weight) * fall_down.float()
        + float(cfg.reward_reached_goal_weight) * reached_goal.float()
    )

    return reward
PY

echo "[OK] wrote $REWARD_FILE"

# ------------------------------------------------------------------
# 3. Patch Go2 avoidance env config / imports / reward branch / dynamic obstacle.
# ------------------------------------------------------------------
python - <<'PY'
from pathlib import Path
import re

p = Path("source/hisaf/hisaf/tasks/direct/go2_avoidance/go2_avoidance_env.py")
text = p.read_text()

# Imports
text = text.replace(
    "from hisaf.locomotion import IsaacLabOfficialGo2FlatLocomotion, JointPDStandLocomotion\n",
    "from hisaf.locomotion import IsaacLabOfficialGo2FlatLocomotion, JointPDStandLocomotion, RslRlGo2FlatLocomotion\n",
)

if "from .go2_avoidance_basic_reward import compute_basic_abs_reward" not in text:
    text = text.replace(
        "from hisaf.locomotion import IsaacLabOfficialGo2FlatLocomotion, JointPDStandLocomotion, RslRlGo2FlatLocomotion\n",
        "from hisaf.locomotion import IsaacLabOfficialGo2FlatLocomotion, JointPDStandLocomotion, RslRlGo2FlatLocomotion\n"
        "from .go2_avoidance_basic_reward import compute_basic_abs_reward\n",
    )

# Config: locomotion mode/path and speed.
replacements = {
    'locomotion_mode = "official_jit"': 'locomotion_mode = "rsl_rl_checkpoint"',
    'locomotion_policy_path = "/home/dion/workplace/HiSAF/hisaf/third_party/go2_locomotion/isaaclab_native_go2_flat_1999iter_20260527_154902/exported/policy.pt"':
        'locomotion_policy_path = "/home/dion/workplace/HiSAF/hisaf/third_party/go2_locomotion/hisaf_go2_flat_bidirectional_3ms_best_model48750_20260624/checkpoints/best.pt"',
    'base_command_vx = 1.000': 'base_command_vx = 3.000',
    'max_command_vx = 1.000': 'max_command_vx = 3.000',
    'max_command_wz = 1.000': 'max_command_wz = 2.000',
    'command_smoothing_alpha = 0.70': 'command_smoothing_alpha = 0.55',
    'dynamic_obstacle_spawn_y_margin = 0.70': 'dynamic_obstacle_spawn_y_margin = 2.00',
    'dynamic_obstacle_exit_y_margin = 0.90': 'dynamic_obstacle_exit_y_margin = 2.20',
}
for old, new in replacements.items():
    text = text.replace(old, new)

# Add config fields if absent.
if "dynamic_obstacle_single_pass" not in text:
    text = text.replace(
        "dynamic_obstacle_mirror_pairs = True\n",
        "dynamic_obstacle_mirror_pairs = True\n"
        "    # Current stage: each dynamic obstacle crosses once per episode only.\n"
        "    dynamic_obstacle_single_pass = True\n",
    )

if "reward_profile = " not in text:
    text = text.replace(
        "reward_reached_goal_weight = 220.0\n",
        "reward_reached_goal_weight = 220.0\n"
        "    # Current stage reward profile. Use basic_abs to disable previous\n"
        "    # state-splitting / dynamic hazard / recenter shaping terms.\n"
        '    reward_profile = "basic_abs"\n',
    )

# Patch _load_locomotion_policy_if_needed to support rsl_rl_checkpoint.
if 'if mode == "rsl_rl_checkpoint":' not in text:
    marker = '''        if mode != "official_jit":
            print(f"[HiSAF][WARN] Unsupported locomotion_mode={mode}; falling back to joint_pd_stand.")
            self.locomotion_policy = JointPDStandLocomotion()
            return
'''
    insert = '''        if mode == "rsl_rl_checkpoint":
            policy_path = Path(str(self.cfg.locomotion_policy_path)).expanduser()
            if not policy_path.is_absolute():
                policy_path = Path.cwd() / policy_path
            try:
                self.locomotion_policy = RslRlGo2FlatLocomotion(policy_path=policy_path, device=self.device)
                print(f"[HiSAF] locomotion adapter loaded: mode={mode}, path={policy_path}")
            except Exception as exc:
                print(f"[HiSAF][WARN] failed to load RSL-RL locomotion policy {policy_path}: {exc}")
                self.locomotion_policy = JointPDStandLocomotion()
            return

'''
    if marker not in text:
        raise RuntimeError("Could not find locomotion mode marker")
    text = text.replace(marker, insert + marker)

# Patch reward entry point.
if 'getattr(self.cfg, "reward_profile", "full")' not in text:
    marker = '''    def _get_rewards(self) -> torch.Tensor:
        root_pos = self.robot.data.root_pos_w
'''
    replacement = '''    def _get_rewards(self) -> torch.Tensor:
        if str(getattr(self.cfg, "reward_profile", "full")) == "basic_abs":
            return compute_basic_abs_reward(self)

        root_pos = self.robot.data.root_pos_w
'''
    if marker not in text:
        raise RuntimeError("Could not find _get_rewards marker")
    text = text.replace(marker, replacement)

# Patch dynamic obstacle single-pass behavior.
old = '''            if torch.any(left_scene):
                ids = torch.nonzero(left_scene, as_tuple=False).squeeze(-1)
                self._set_obstacle_far_away(ids)
                self.obstacle_spawn_timer[ids] = self._sample_dynamic_spawn_delay(len(ids))

        inactive_dynamic = is_dynamic & (~self.obstacle_active)
        if torch.any(inactive_dynamic):
            ids = torch.nonzero(inactive_dynamic, as_tuple=False).squeeze(-1)
            self.obstacle_spawn_timer[ids] -= dt
            ready = ids[self.obstacle_spawn_timer[ids] <= 0.0]
            if len(ready) > 0:
                self._respawn_dynamic_obstacles(ready)
'''
new = '''            if torch.any(left_scene):
                ids = torch.nonzero(left_scene, as_tuple=False).squeeze(-1)
                self._set_obstacle_far_away(ids)
                # Current stage: dynamic obstacle crosses once per episode only.
                # Do not respawn after it exits the scene.
                if bool(getattr(self.cfg, "dynamic_obstacle_single_pass", True)):
                    self.obstacle_spawn_timer[ids] = 1.0e9
                else:
                    self.obstacle_spawn_timer[ids] = self._sample_dynamic_spawn_delay(len(ids))

        # Current stage: if single-pass is enabled, inactive dynamic obstacles
        # after exit stay inactive until the next environment reset.
        if bool(getattr(self.cfg, "dynamic_obstacle_single_pass", True)):
            inactive_dynamic = is_dynamic & (~self.obstacle_active) & (self.obstacle_spawn_timer < 1.0e8)
        else:
            inactive_dynamic = is_dynamic & (~self.obstacle_active)

        if torch.any(inactive_dynamic):
            ids = torch.nonzero(inactive_dynamic, as_tuple=False).squeeze(-1)
            self.obstacle_spawn_timer[ids] -= dt
            ready = ids[self.obstacle_spawn_timer[ids] <= 0.0]
            if len(ready) > 0:
                self._respawn_dynamic_obstacles(ready)
'''
if old not in text:
    raise RuntimeError("Could not find dynamic obstacle update block")
text = text.replace(old, new)

p.write_text(text)
print("[OK] patched go2_avoidance_env.py")
PY

# ------------------------------------------------------------------
# 4. Verification checks.
# ------------------------------------------------------------------
echo
echo "===== Verify predictive model loop ====="
grep -n "future_steps = 5\\|for step in range(self.future_steps)\\|_last_future_hidden\\|return self.post" \
  source/hisaf/hisaf/learning/models/temporal_predictive_transformer.py

echo
echo "===== Verify env config changes ====="
grep -n "reward_profile\\|locomotion_mode\\|locomotion_policy_path\\|base_command_vx\\|max_command_vx\\|max_command_wz\\|dynamic_obstacle_spawn_y_margin\\|dynamic_obstacle_exit_y_margin\\|dynamic_obstacle_single_pass" \
  "$ENV_FILE"

echo
echo "===== Verify 3ms checkpoint exists ====="
ls -lh third_party/go2_locomotion/hisaf_go2_flat_bidirectional_3ms_best_model48750_20260624/checkpoints/best.pt

echo
echo "===== Static compile ====="
python -m py_compile \
  "$LOCO_FILE" \
  "$LOCO_INIT" \
  "$REWARD_FILE" \
  "$ENV_FILE" \
  source/hisaf/hisaf/learning/models/temporal_predictive_transformer.py

echo
echo "============================================================"
echo "[HiSAF] Current-stage task patch finished"
echo "============================================================"
