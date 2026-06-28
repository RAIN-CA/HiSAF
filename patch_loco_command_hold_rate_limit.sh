#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf

ENV_FILE="source/hisaf/hisaf/tasks/direct/go2_avoidance/go2_avoidance_env.py"

STAMP="$(date +%Y%m%d_%H%M%S)"
BK="tmp/patch_backups/loco_command_hold_rate_limit_${STAMP}"
mkdir -p "$BK"
cp -av "$ENV_FILE" "$BK/go2_avoidance_env.py.bak"

python - <<'PY'
from pathlib import Path

p = Path("source/hisaf/hisaf/tasks/direct/go2_avoidance/go2_avoidance_env.py")
text = p.read_text()

# ---------------------------------------------------------------------
# 1. Add cfg fields after command_smoothing_alpha.
# ---------------------------------------------------------------------
if "locomotion_command_publish_interval_s" not in text:
    old = "    command_smoothing_alpha = 0.55\n"
    new = """    command_smoothing_alpha = 0.55

    # Bridge layer between high-level avoidance policy and low-level locomotion prior.
    #
    # Official IsaacLab velocity locomotion runs low-level policy at 50Hz
    # but holds sampled velocity commands for long intervals
    # (base_velocity.resampling_time_range=(10.0, 10.0)).
    #
    # For avoidance we still need faster command changes than 10s, but should not
    # republish a new command every 20ms when the discrete high-level class is unchanged.
    locomotion_command_hold_if_class_unchanged = True
    locomotion_command_publish_interval_s = 0.10
    locomotion_command_update_on_class_change = True
    locomotion_command_rate_limit = True
    locomotion_command_max_lin_accel = 6.0
    locomotion_command_max_ang_accel = 8.0
    locomotion_command_deadband = 1.0e-4
"""
    if old not in text:
        raise RuntimeError("Cannot find command_smoothing_alpha config line")
    text = text.replace(old, new)

# ---------------------------------------------------------------------
# 2. Add buffers after locomotion_command_w init.
# ---------------------------------------------------------------------
if "self.locomotion_desired_command_w" not in text:
    old = """        # Base/body-frame locomotion command [vx_b, vy_b, wz_b].
        self.locomotion_command_w = torch.zeros(self.num_envs, 3, device=self.device)
        self.locomotion_last_action = torch.zeros_like(self.robot.data.default_joint_pos)
"""
    new = """        # Base/body-frame locomotion command [vx_b, vy_b, wz_b].
        #
        # locomotion_desired_command_w:
        #   instant target decoded from high-level action.
        #
        # locomotion_command_w:
        #   actually published/held command consumed by the locomotion prior.
        self.locomotion_command_w = torch.zeros(self.num_envs, 3, device=self.device)
        self.locomotion_desired_command_w = torch.zeros(self.num_envs, 3, device=self.device)
        self.locomotion_command_publish_timer = torch.zeros(self.num_envs, device=self.device)
        self.locomotion_last_published_direction_ids = torch.full(
            (self.num_envs,), -1, dtype=torch.long, device=self.device
        )
        self.locomotion_last_published_yaw_ids = torch.full(
            (self.num_envs,), -1, dtype=torch.long, device=self.device
        )
        self.locomotion_command_update_mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.locomotion_last_action = torch.zeros_like(self.robot.data.default_joint_pos)
"""
    if old not in text:
        raise RuntimeError("Cannot find locomotion_command_w init block")
    text = text.replace(old, new)

# ---------------------------------------------------------------------
# 3. Replace _compute_locomotion_command().
# ---------------------------------------------------------------------
start = text.index("    def _compute_locomotion_command(self):")
end = text.index("    def _compute_locomotion_policy_target(self):", start)

new_func = r'''    def _compute_locomotion_command(self):
        """Decode high-level action and publish a held/rate-limited locomotion command.

        Official manager-based locomotion uses a command manager:
        - low-level locomotion policy runs every env step, 50Hz here;
        - velocity command is held for a much longer resampling interval.

        This bridge mimics that shape:
        - high-level policy may produce logits every 20ms;
        - command is only refreshed when class changes or publish timer expires;
        - if class is unchanged, the previous command is held;
        - when changed, command transition is rate-limited.
        """
        self._compute_goal_command()

        dt = float(self.cfg.sim.dt * self.cfg.decimation)
        publish_interval = max(float(self.cfg.locomotion_command_publish_interval_s), dt)

        direction_ids, yaw_ids = self._select_command_from_action()
        direction_table = self._get_direction_table()
        yaw_table = self._get_yaw_table()

        selected_dir_b = direction_table[direction_ids]
        selected_wz = yaw_table[yaw_ids]

        speed = torch.full((self.num_envs,), float(self.cfg.base_command_vx), device=self.device)
        target_cmd = torch.zeros_like(self.locomotion_command_w)
        target_cmd[:, 0] = speed * selected_dir_b[:, 0]
        target_cmd[:, 1] = speed * selected_dir_b[:, 1]
        target_cmd[:, 2] = selected_wz

        self.locomotion_desired_command_w[:] = target_cmd

        # Soft regularization terms for training diagnostics/reward.
        self.raw_direction_switch_penalty[:] = (
            self.selected_direction_ids != self.prev_selected_direction_ids
        ).float()
        self.raw_yaw_switch_penalty[:] = (
            self.selected_yaw_ids != self.prev_selected_yaw_ids
        ).float()
        self.command_delta_penalty[:] = torch.norm(
            target_cmd - self.prev_locomotion_target_cmd, dim=-1
        )

        self.prev_selected_direction_ids[:] = self.selected_direction_ids
        self.prev_selected_yaw_ids[:] = self.selected_yaw_ids
        self.prev_locomotion_target_cmd[:] = target_cmd

        # Timer counts down each env step. When it reaches zero, command can be refreshed.
        self.locomotion_command_publish_timer -= dt
        timer_due = self.locomotion_command_publish_timer <= 0.0

        direction_changed = direction_ids != self.locomotion_last_published_direction_ids
        yaw_changed = yaw_ids != self.locomotion_last_published_yaw_ids
        class_changed = direction_changed | yaw_changed

        update_mask = timer_due.clone()
        if bool(self.cfg.locomotion_command_update_on_class_change):
            update_mask |= class_changed

        if not bool(self.cfg.locomotion_command_hold_if_class_unchanged):
            update_mask[:] = True

        delta_norm = torch.norm(target_cmd - self.locomotion_command_w, dim=-1)
        update_mask &= delta_norm > float(self.cfg.locomotion_command_deadband)

        self.locomotion_command_update_mask[:] = update_mask

        if torch.any(update_mask):
            current = self.locomotion_command_w[update_mask]
            desired = target_cmd[update_mask]

            if bool(self.cfg.locomotion_command_rate_limit):
                delta = desired - current

                # Rate limit per publish interval, not per physics substep.
                max_lin_delta = float(self.cfg.locomotion_command_max_lin_accel) * publish_interval
                max_ang_delta = float(self.cfg.locomotion_command_max_ang_accel) * publish_interval

                delta[:, 0] = delta[:, 0].clamp(-max_lin_delta, max_lin_delta)
                delta[:, 1] = delta[:, 1].clamp(-max_lin_delta, max_lin_delta)
                delta[:, 2] = delta[:, 2].clamp(-max_ang_delta, max_ang_delta)

                new_cmd = current + delta
            else:
                # Legacy low-pass smoothing, but only when command is actually published.
                alpha = float(self.cfg.command_smoothing_alpha)
                alpha = min(max(alpha, 0.0), 0.99)
                new_cmd = alpha * current + (1.0 - alpha) * desired

            self.locomotion_command_w[update_mask] = new_cmd
            self.locomotion_command_publish_timer[update_mask] = publish_interval
            self.locomotion_last_published_direction_ids[update_mask] = direction_ids[update_mask]
            self.locomotion_last_published_yaw_ids[update_mask] = yaw_ids[update_mask]

        if self._force_forward_loco:
            # Debug mode: bypass HiSAF policy action decoding and send a held
            # fixed forward command to the low-level locomotion policy.
            self.locomotion_command_w.zero_()
            self.locomotion_command_w[:, 0] = float(self.cfg.base_command_vx)
            self.locomotion_command_w[:, 1] = 0.0
            self.locomotion_command_w[:, 2] = 0.0
            self.locomotion_command_publish_timer[:] = publish_interval
            self.locomotion_command_update_mask[:] = False
            if self._debug_loco_enabled and self._loco_debug_counter == 0:
                print("[HiSAF][LOCO_DEBUG] HISAF_FORCE_FORWARD_COMMAND active")

'''
text = text[:start] + new_func + text[end:]

# ---------------------------------------------------------------------
# 4. Extend debug print.
# ---------------------------------------------------------------------
if "locomotion_desired_command_0" not in text:
    old = """                    print("  locomotion_command_mean:", self.locomotion_command_w.mean(dim=0).detach().cpu().tolist())
                    print("  locomotion_command_0:", self.locomotion_command_w[0].detach().cpu().tolist())
                    print("  locomotion_action_absmax:", float(action.abs().max().detach().cpu()))
"""
    new = """                    print("  locomotion_command_mean:", self.locomotion_command_w.mean(dim=0).detach().cpu().tolist())
                    print("  locomotion_command_0:", self.locomotion_command_w[0].detach().cpu().tolist())
                    print("  locomotion_desired_command_0:", self.locomotion_desired_command_w[0].detach().cpu().tolist())
                    print("  locomotion_update_rate:", float(self.locomotion_command_update_mask.float().mean().detach().cpu()))
                    print("  locomotion_publish_timer_0:", float(self.locomotion_command_publish_timer[0].detach().cpu()))
                    print("  locomotion_action_absmax:", float(action.abs().max().detach().cpu()))
"""
    if old not in text:
        raise RuntimeError("Cannot find debug print command block")
    text = text.replace(old, new)

# ---------------------------------------------------------------------
# 5. Reset new buffers.
# ---------------------------------------------------------------------
if "self.locomotion_desired_command_w[env_ids] = 0.0" not in text:
    old = """        self.locomotion_command_w[env_ids] = 0.0
        self.locomotion_last_action[env_ids] = 0.0
"""
    new = """        self.locomotion_command_w[env_ids] = 0.0
        self.locomotion_desired_command_w[env_ids] = 0.0
        self.locomotion_command_publish_timer[env_ids] = 0.0
        self.locomotion_last_published_direction_ids[env_ids] = -1
        self.locomotion_last_published_yaw_ids[env_ids] = -1
        self.locomotion_command_update_mask[env_ids] = False
        self.locomotion_last_action[env_ids] = 0.0
"""
    if old not in text:
        raise RuntimeError("Cannot find reset locomotion command block")
    text = text.replace(old, new)

p.write_text(text)
print("[OK] patched locomotion command hold/rate-limit bridge")
PY

python -m py_compile "$ENV_FILE"

grep -n \
  "locomotion_command_publish_interval_s\|locomotion_command_max_lin_accel\|locomotion_desired_command_w\|locomotion_update_rate\|def _compute_locomotion_command" \
  "$ENV_FILE"

echo "[OK] patch_loco_command_hold_rate_limit finished"
