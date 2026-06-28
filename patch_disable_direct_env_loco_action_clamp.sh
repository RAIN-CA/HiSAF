#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf

ENV_FILE="source/hisaf/hisaf/tasks/direct/go2_avoidance/go2_avoidance_env.py"

STAMP="$(date +%Y%m%d_%H%M%S)"
BK="tmp/patch_backups/disable_direct_env_loco_action_clamp_${STAMP}"
mkdir -p "$BK"
cp -av "$ENV_FILE" "$BK/go2_avoidance_env.py.bak"

python - <<'PY'
from pathlib import Path

p = Path("source/hisaf/hisaf/tasks/direct/go2_avoidance/go2_avoidance_env.py")
text = p.read_text()

old = """        action = torch.clamp(action, -1.0, 1.0)
        self.locomotion_joint_pos_target[:] = (
            self.robot.data.default_joint_pos + action * float(self.cfg.locomotion_action_scale)
        )
"""

new = """        # Match IsaacLab JointPositionAction behavior:
        #   processed_action = raw_action * scale + offset
        #
        # Do not clamp the raw locomotion policy output by default. The standalone
        # manager-based locomotion task does not add an unconditional raw-action
        # clamp here unless an explicit action cfg.clip is configured.
        if os.environ.get("HISAF_DIRECT_LOCO_CLAMP_ACTION", "0") == "1":
            action_for_target = torch.clamp(action, -1.0, 1.0)
        else:
            action_for_target = action

        self.locomotion_joint_pos_target[:] = (
            self.robot.data.default_joint_pos + action_for_target * float(self.cfg.locomotion_action_scale)
        )
"""

if old not in text:
    raise RuntimeError("Could not find DirectRLEnv locomotion action clamp block")

text = text.replace(old, new)

# Make debug show raw action and target delta clearly.
if "locomotion_action_raw_absmax" not in text:
    text = text.replace(
        """                    print("  locomotion_action_absmax:", float(action.abs().max().detach().cpu()))
                    print("  locomotion_action_0:", action[0].detach().cpu().tolist())
                    joint_delta = self.locomotion_joint_pos_target - self.robot.data.default_joint_pos
""",
        """                    print("  locomotion_action_raw_absmax:", float(action.abs().max().detach().cpu()))
                    print("  locomotion_action_absmax:", float(action.abs().max().detach().cpu()))
                    print("  locomotion_action_0:", action[0].detach().cpu().tolist())
                    joint_delta = self.locomotion_joint_pos_target - self.robot.data.default_joint_pos
""",
    )

p.write_text(text)
print("[OK] DirectRLEnv locomotion raw action clamp is now optional")
PY

python -m py_compile "$ENV_FILE"

grep -n \
  "HISAF_DIRECT_LOCO_CLAMP_ACTION\\|action_for_target\\|locomotion_action_raw_absmax\\|joint_delta_absmax" \
  "$ENV_FILE" | head -n 80

echo "[OK] patch_disable_direct_env_loco_action_clamp complete"
