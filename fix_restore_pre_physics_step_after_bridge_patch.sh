#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf

ENV_FILE="source/hisaf/hisaf/tasks/direct/go2_avoidance/go2_avoidance_env.py"

STAMP="$(date +%Y%m%d_%H%M%S)"
BK="tmp/patch_backups/restore_pre_physics_step_${STAMP}"
mkdir -p "$BK"
cp -av "$ENV_FILE" "$BK/go2_avoidance_env.py.bak"

python - <<'PY'
from pathlib import Path

p = Path("source/hisaf/hisaf/tasks/direct/go2_avoidance/go2_avoidance_env.py")
text = p.read_text()

if "    def _pre_physics_step(self, actions: torch.Tensor):" in text:
    print("[OK] _pre_physics_step already exists; no insertion needed")
else:
    apply_marker = "    def _apply_action(self):"
    if apply_marker not in text:
        raise RuntimeError("Cannot find _apply_action marker to insert _pre_physics_step before it")

    pre_func = r'''    def _pre_physics_step(self, actions: torch.Tensor):
        """DirectRLEnv hook called once per policy step before physics substeps.

        IsaacLab DirectRLEnv requires this method to be implemented by the task.
        This method keeps the HiSAF high-level action path intact:

            high-level action logits
                -> 3x3x3 vx/vy/wz command decoding
                -> held/rate-limited locomotion command
                -> Go2 RSL-RL locomotion prior
                -> official-style JointPositionAction bridge
                -> joint position targets

        Debug modes:
            HISAF_DEBUG_POLICY_COMMAND=1
                writes fixed high-level logits into self.actions, but still goes
                through _select_command_from_action().

            HISAF_FORCE_FORWARD_COMMAND=1
                bypasses high-level command decoding inside
                _compute_locomotion_command(), but still runs the low-level
                locomotion prior and action bridge.
        """

        self.prev_actions[:] = self.actions
        self.actions[:] = torch.clamp(actions, -10.0, 10.0)

        # Debug/probe mode:
        # Mimic a trained high-level policy by writing logits into the action tensor.
        # This does NOT bypass the avoidance action decoding path.
        if os.environ.get("HISAF_DEBUG_POLICY_COMMAND", "0") == "1":
            vx_id = int(os.environ.get("HISAF_DEBUG_VX_ID", "2"))
            vy_id = int(os.environ.get("HISAF_DEBUG_VY_ID", "1"))
            wz_id = int(os.environ.get("HISAF_DEBUG_WZ_ID", "1"))
            logit = float(os.environ.get("HISAF_DEBUG_LOGIT", "10.0"))

            vx_id = max(0, min(2, vx_id))
            vy_id = max(0, min(2, vy_id))
            wz_id = max(0, min(2, wz_id))

            self.actions.zero_()
            self.actions[:, vx_id] = logit
            self.actions[:, 3 + vy_id] = logit
            self.actions[:, 6 + wz_id] = logit

            if self._debug_loco_enabled and self._loco_debug_counter == 0:
                print(
                    "[HiSAF][LOCO_DEBUG] HISAF_DEBUG_POLICY_COMMAND active: "
                    f"vx_id={vx_id}, vy_id={vy_id}, wz_id={wz_id}, logit={logit}"
                )

        dt = self.cfg.sim.dt * self.cfg.decimation

        self._update_dynamic_obstacles(float(dt))

        self._compute_locomotion_command()
        self._compute_locomotion_policy_target()
        self._sync_obstacle_to_sim()

'''

    text = text.replace(apply_marker, pre_func + apply_marker)
    p.write_text(text)
    print("[OK] restored _pre_physics_step before _apply_action")

PY

python -m py_compile "$ENV_FILE"

echo
echo "===== verify DirectRLEnv hooks ====="
grep -n "def _compute_locomotion_policy_target\|def _pre_physics_step\|def _apply_action" "$ENV_FILE"

echo
echo "===== verify bridge imports/hooks ====="
grep -n "Go2OfficialJointPositionActionBridge\|locomotion_action_bridge\|apply_full_target" "$ENV_FILE" | head -n 80

echo
echo "[OK] _pre_physics_step restore patch complete"
