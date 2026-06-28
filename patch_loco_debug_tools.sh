#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf

ENV_FILE="source/hisaf/hisaf/tasks/direct/go2_avoidance/go2_avoidance_env.py"
PLAY_FILE="scripts/skrl/play.py"

STAMP="$(date +%Y%m%d_%H%M%S)"
mkdir -p tmp/patch_backups/loco_debug_${STAMP}
cp -av "$ENV_FILE" "tmp/patch_backups/loco_debug_${STAMP}/go2_avoidance_env.py.bak"
cp -av "$PLAY_FILE" "tmp/patch_backups/loco_debug_${STAMP}/play.py.bak"

python - <<'PY'
from pathlib import Path

p = Path("source/hisaf/hisaf/tasks/direct/go2_avoidance/go2_avoidance_env.py")
text = p.read_text()

# Add counters / env switches after _printed_loco_debug
if "self._loco_debug_counter" not in text:
    text = text.replace(
        "        self._printed_loco_debug = False\n",
        "        self._printed_loco_debug = False\n"
        "        self._loco_debug_counter = 0\n"
        "        self._force_forward_loco = os.environ.get('HISAF_FORCE_FORWARD_COMMAND', '0') == '1'\n"
        "        self._debug_loco_enabled = os.environ.get('HISAF_LOCO_DEBUG', '0') == '1'\n"
        "        self._debug_loco_every = max(1, int(os.environ.get('HISAF_LOCO_DEBUG_EVERY', '25')))\n"
        "        self._debug_loco_max = max(1, int(os.environ.get('HISAF_LOCO_DEBUG_MAX', '200')))\n"
    )

# Force-forward override after smoothing update in _compute_locomotion_command
if "HISAF_FORCE_FORWARD_COMMAND active" not in text:
    old = "        self.locomotion_command_w[:] = alpha * self.locomotion_command_w + (1.0 - alpha) * target_cmd\n"
    new = """        self.locomotion_command_w[:] = alpha * self.locomotion_command_w + (1.0 - alpha) * target_cmd

        if self._force_forward_loco:
            # Debug mode: bypass HiSAF policy action decoding and send fixed 3m/s
            # forward command to the low-level locomotion policy.
            self.locomotion_command_w.zero_()
            self.locomotion_command_w[:, 0] = float(self.cfg.base_command_vx)
            self.locomotion_command_w[:, 1] = 0.0
            self.locomotion_command_w[:, 2] = 0.0
            if self._debug_loco_enabled and self._loco_debug_counter == 0:
                print("[HiSAF][LOCO_DEBUG] HISAF_FORCE_FORWARD_COMMAND active")
"""
    if old not in text:
        raise RuntimeError("Could not find locomotion_command smoothing line")
    text = text.replace(old, new)

# Replace one-shot debug block with periodic rich debug
old = """        if os.environ.get("HISAF_LOCO_DEBUG", "0") == "1" and not self._printed_loco_debug:
            print("[HiSAF LOCO DEBUG]")
            print("  locomotion_policy:", type(self.locomotion_policy))
            print("  locomotion_command_b[0]:", self.locomotion_command_w[0].detach().cpu().tolist())
            print("  locomotion_action[0]:", action[0].detach().cpu().tolist())
            print("  joint_pos_target[0]:", self.locomotion_joint_pos_target[0].detach().cpu().tolist())
            print("  default_joint_pos[0]:", self.robot.data.default_joint_pos[0].detach().cpu().tolist())
            self._printed_loco_debug = True
"""
new = """        if self._debug_loco_enabled and self._loco_debug_counter < self._debug_loco_max:
            if self._loco_debug_counter % self._debug_loco_every == 0:
                with torch.no_grad():
                    joint_delta = self.locomotion_joint_pos_target - self.robot.data.default_joint_pos
                    print("[HiSAF][LOCO_DEBUG]")
                    print("  step:", self._loco_debug_counter)
                    print("  locomotion_policy:", type(self.locomotion_policy).__name__)
                    print("  selected_direction_ids[0:8]:", self.selected_direction_ids[:8].detach().cpu().tolist())
                    print("  selected_yaw_ids[0:8]:", self.selected_yaw_ids[:8].detach().cpu().tolist())
                    print("  locomotion_command_mean:", self.locomotion_command_w.mean(dim=0).detach().cpu().tolist())
                    print("  locomotion_command_0:", self.locomotion_command_w[0].detach().cpu().tolist())
                    print("  locomotion_action_absmax:", float(action.abs().max().detach().cpu()))
                    print("  locomotion_action_0:", action[0].detach().cpu().tolist())
                    print("  joint_delta_absmax:", float(joint_delta.abs().max().detach().cpu()))
                    print("  joint_target_0:", self.locomotion_joint_pos_target[0].detach().cpu().tolist())
                    print("  root_lin_vel_b_mean:", self.robot.data.root_lin_vel_b.mean(dim=0).detach().cpu().tolist())
                    print("  root_ang_vel_b_mean:", self.robot.data.root_ang_vel_b.mean(dim=0).detach().cpu().tolist())
            self._loco_debug_counter += 1
"""
if old not in text:
    raise RuntimeError("Could not find old one-shot loco debug block")
text = text.replace(old, new)

# Make exception always visible in debug mode and include type
old = """        except Exception as exc:
            if os.environ.get("HISAF_LOCO_DEBUG", "0") == "1":
                print(f"[HiSAF][WARN] locomotion adapter failed: {exc}")
            self.locomotion_joint_pos_target[:] = self.robot.data.default_joint_pos
            self.locomotion_last_action[:] = 0.0
            return
"""
new = """        except Exception as exc:
            if self._debug_loco_enabled:
                import traceback
                print(f"[HiSAF][WARN] locomotion adapter failed: {type(exc).__name__}: {exc}")
                traceback.print_exc()
            self.locomotion_joint_pos_target[:] = self.robot.data.default_joint_pos
            self.locomotion_last_action[:] = 0.0
            return
"""
if old not in text:
    raise RuntimeError("Could not find locomotion exception block")
text = text.replace(old, new)

p.write_text(text)
print("[OK] patched go2_avoidance_env.py")
PY

python - <<'PY'
from pathlib import Path

p = Path("scripts/skrl/play.py")
text = p.read_text()

# Add max-step control to avoid infinite headless play.
if "HISAF_PLAY_MAX_STEPS" not in text:
    old = """    timestep = 0
    # simulate environment
    while simulation_app.is_running():
"""
    new = """    timestep = 0
    max_steps = int(os.environ.get("HISAF_PLAY_MAX_STEPS", "0"))
    if max_steps > 0:
        print(f"[HiSAF] HISAF_PLAY_MAX_STEPS={max_steps}")

    # simulate environment
    while simulation_app.is_running():
"""
    if old not in text:
        raise RuntimeError("Could not find play loop marker")
    text = text.replace(old, new)

    old = """        if args_cli.video:
            timestep += 1
            # exit the play loop after recording one video
            if timestep == args_cli.video_length:
                break
"""
    new = """        timestep += 1
        if max_steps > 0 and timestep >= max_steps:
            print(f"[HiSAF] Reached HISAF_PLAY_MAX_STEPS={max_steps}; exiting play loop")
            break

        if args_cli.video:
            # exit the play loop after recording one video
            if timestep == args_cli.video_length:
                break
"""
    if old not in text:
        raise RuntimeError("Could not find video timestep block")
    text = text.replace(old, new)

p.write_text(text)
print("[OK] patched scripts/skrl/play.py")
PY

python -m py_compile \
  source/hisaf/hisaf/tasks/direct/go2_avoidance/go2_avoidance_env.py \
  scripts/skrl/play.py

echo "[OK] loco debug patch applied"
