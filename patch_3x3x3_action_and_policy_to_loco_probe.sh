#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf

ENV_FILE="source/hisaf/hisaf/tasks/direct/go2_avoidance/go2_avoidance_env.py"
STAMP="$(date +%Y%m%d_%H%M%S)"
BK="tmp/patch_backups/action_3x3x3_policy_to_loco_probe_${STAMP}"
mkdir -p "$BK"
cp -av "$ENV_FILE" "$BK/go2_avoidance_env.py.bak"

echo "============================================================"
echo "[1/5] Patch action space to vx/vy/wz = 3/3/3"
echo "============================================================"

python - <<'PY'
from pathlib import Path
import re

p = Path("source/hisaf/hisaf/tasks/direct/go2_avoidance/go2_avoidance_env.py")
text = p.read_text()

# Header comment and action space.
text = text.replace(
    "        output = 9 translation-direction logits + 7 yaw-class logits",
    "        output = 3 vx logits + 3 vy logits + 3 wz logits",
)
text = text.replace(
    "    # 9 translation classes + 7 yaw classes\n    action_space = 16",
    "    # 3 vx classes + 3 vy classes + 3 wz/yaw-rate classes\n    action_space = 9",
)

# Main config values.
text = re.sub(r"base_command_vx\s*=\s*[-+0-9.]+", "base_command_vx = 2.000", text)
text = re.sub(r"max_command_vx\s*=\s*[-+0-9.]+", "max_command_vx = 2.000", text)
text = re.sub(r"max_command_wz\s*=\s*[-+0-9.]+", "max_command_wz = 2.000", text)
text = re.sub(r"yaw_num_classes\s*=\s*[0-9]+", "yaw_num_classes = 3", text)

# Keep old derived direction ids for reward logic compatibility,
# but model no longer outputs direction logits directly.
if "vx_num_classes = 3" not in text:
    text = text.replace(
        "    direction_num_classes = 9\n    yaw_num_classes = 3",
        "    # Model action logits are component-wise velocity classes.\n"
        "    vx_num_classes = 3\n"
        "    vy_num_classes = 3\n"
        "    yaw_num_classes = 3\n\n"
        "    # Derived 9-way direction id is retained for old reward diagnostics.\n"
        "    direction_num_classes = 9",
    )

if "max_command_vy" not in text:
    text = text.replace(
        "    max_command_vx = 2.000\n    max_command_wz = 2.000",
        "    max_command_vx = 2.000\n"
        "    # Lateral range follows the 3ms locomotion prior range by default.\n"
        "    max_command_vy = 1.000\n"
        "    max_command_wz = 2.000",
    )

p.write_text(text)
print("[OK] cfg action_space=9, vx/vy/wz classes=3/3/3")
PY

echo
echo "============================================================"
echo "[2/5] Patch buffers for selected_vx/vy/wz ids"
echo "============================================================"

python - <<'PY'
from pathlib import Path

p = Path("source/hisaf/hisaf/tasks/direct/go2_avoidance/go2_avoidance_env.py")
text = p.read_text()

if "self.selected_vx_ids" not in text:
    old = """        self.selected_direction_ids = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.selected_yaw_ids = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.prev_selected_direction_ids = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.prev_selected_yaw_ids = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
"""
    new = """        self.selected_vx_ids = torch.ones(self.num_envs, dtype=torch.long, device=self.device)
        self.selected_vy_ids = torch.ones(self.num_envs, dtype=torch.long, device=self.device)
        self.selected_wz_ids = torch.ones(self.num_envs, dtype=torch.long, device=self.device)

        # Derived compatibility ids used by the existing reward terms.
        self.selected_direction_ids = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.selected_yaw_ids = torch.ones(self.num_envs, dtype=torch.long, device=self.device)
        self.prev_selected_direction_ids = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.prev_selected_yaw_ids = torch.ones(self.num_envs, dtype=torch.long, device=self.device)
"""
    if old not in text:
        raise RuntimeError("Could not find selected id buffer block")
    text = text.replace(old, new)

p.write_text(text)
print("[OK] selected_vx_ids/selected_vy_ids/selected_wz_ids buffers added")
PY

echo
echo "============================================================"
echo "[3/5] Replace command selection with component-wise vx/vy/wz decoding"
echo "============================================================"

python - <<'PY'
from pathlib import Path

p = Path("source/hisaf/hisaf/tasks/direct/go2_avoidance/go2_avoidance_env.py")
text = p.read_text()

start = text.index("    def _get_direction_table(self) -> torch.Tensor:")
end = text.index("    def _compute_locomotion_command(self):", start)

new_block = r'''    def _get_vx_table(self) -> torch.Tensor:
        # ids: 0 -> backward, 1 -> zero, 2 -> forward
        return torch.tensor(
            [-float(self.cfg.max_command_vx), 0.0, float(self.cfg.max_command_vx)],
            device=self.device,
            dtype=torch.float32,
        )

    def _get_vy_table(self) -> torch.Tensor:
        # ids: 0 -> right/negative lateral, 1 -> zero, 2 -> left/positive lateral
        return torch.tensor(
            [-float(self.cfg.max_command_vy), 0.0, float(self.cfg.max_command_vy)],
            device=self.device,
            dtype=torch.float32,
        )

    def _get_yaw_table(self) -> torch.Tensor:
        # ids: 0 -> negative yaw, 1 -> zero yaw, 2 -> positive yaw
        return torch.tensor(
            [-float(self.cfg.max_command_wz), 0.0, float(self.cfg.max_command_wz)],
            device=self.device,
            dtype=torch.float32,
        )

    def _component_ids_to_direction_ids(self, vx_ids: torch.Tensor, vy_ids: torch.Tensor) -> torch.Tensor:
        """Convert 3x3 component classes to the old 9-way direction id.

        Old direction ids used by existing reward code:
            0: forward
            1: backward
            2: left
            3: right
            4: forward-left
            5: backward-left
            6: forward-right
            7: backward-right
            8: stop
        """
        vx_sign = vx_ids - 1  # 0,1,2 -> -1,0,+1
        vy_sign = vy_ids - 1

        direction_ids = torch.full_like(vx_ids, 8)

        forward = vx_sign > 0
        backward = vx_sign < 0
        left = vy_sign > 0
        right = vy_sign < 0
        zero_x = vx_sign == 0
        zero_y = vy_sign == 0

        direction_ids[forward & zero_y] = 0
        direction_ids[backward & zero_y] = 1
        direction_ids[zero_x & left] = 2
        direction_ids[zero_x & right] = 3
        direction_ids[forward & left] = 4
        direction_ids[backward & left] = 5
        direction_ids[forward & right] = 6
        direction_ids[backward & right] = 7
        direction_ids[zero_x & zero_y] = 8

        return direction_ids

    def _select_command_from_action(self):
        n_vx = int(self.cfg.vx_num_classes)
        n_vy = int(self.cfg.vy_num_classes)
        n_wz = int(self.cfg.yaw_num_classes)

        if n_vx != 3 or n_vy != 3 or n_wz != 3:
            raise RuntimeError(
                f"Expected vx/vy/wz classes to be 3/3/3, got {n_vx}/{n_vy}/{n_wz}"
            )

        vx_logits = self.actions[:, 0:3]
        vy_logits = self.actions[:, 3:6]
        wz_logits = self.actions[:, 6:9]

        # Tie-break:
        #   all-zero action -> forward vx, zero vy, zero wz.
        eps = float(self.cfg.action_tie_break_epsilon)

        vx_bias = torch.zeros((3,), device=self.device)
        vy_bias = torch.zeros((3,), device=self.device)
        wz_bias = torch.zeros((3,), device=self.device)

        vx_bias[2] = eps  # forward
        vy_bias[1] = eps  # no lateral
        wz_bias[1] = eps  # no yaw

        vx_ids = torch.argmax(vx_logits + vx_bias.unsqueeze(0), dim=-1)
        vy_ids = torch.argmax(vy_logits + vy_bias.unsqueeze(0), dim=-1)
        wz_ids = torch.argmax(wz_logits + wz_bias.unsqueeze(0), dim=-1)

        direction_ids = self._component_ids_to_direction_ids(vx_ids, vy_ids)
        yaw_ids = wz_ids

        self.selected_vx_ids[:] = vx_ids
        self.selected_vy_ids[:] = vy_ids
        self.selected_wz_ids[:] = wz_ids

        self.selected_direction_ids[:] = direction_ids
        self.selected_yaw_ids[:] = yaw_ids

        self.selected_direction_onehot.zero_()
        self.selected_direction_onehot.scatter_(1, direction_ids.unsqueeze(-1), 1.0)

        self.selected_yaw_onehot.zero_()
        self.selected_yaw_onehot.scatter_(1, yaw_ids.unsqueeze(-1), 1.0)

        return vx_ids, vy_ids, wz_ids, direction_ids, yaw_ids

'''
text = text[:start] + new_block + text[end:]
p.write_text(text)
print("[OK] replaced _select_command_from_action with 3x3x3 component decoding")
PY

echo
echo "============================================================"
echo "[4/5] Patch locomotion command computation and debug action override"
echo "============================================================"

python - <<'PY'
from pathlib import Path

p = Path("source/hisaf/hisaf/tasks/direct/go2_avoidance/go2_avoidance_env.py")
text = p.read_text()

old = """        direction_ids, yaw_ids = self._select_command_from_action()
        direction_table = self._get_direction_table()
        yaw_table = self._get_yaw_table()

        selected_dir_b = direction_table[direction_ids]
        selected_wz = yaw_table[yaw_ids]

        speed = torch.full((self.num_envs,), float(self.cfg.base_command_vx), device=self.device)
        target_cmd = torch.zeros_like(self.locomotion_command_w)
        target_cmd[:, 0] = speed * selected_dir_b[:, 0]
        target_cmd[:, 1] = speed * selected_dir_b[:, 1]
        target_cmd[:, 2] = selected_wz
"""

new = """        vx_ids, vy_ids, wz_ids, direction_ids, yaw_ids = self._select_command_from_action()
        vx_table = self._get_vx_table()
        vy_table = self._get_vy_table()
        yaw_table = self._get_yaw_table()

        target_cmd = torch.zeros_like(self.locomotion_command_w)
        target_cmd[:, 0] = vx_table[vx_ids]
        target_cmd[:, 1] = vy_table[vy_ids]
        target_cmd[:, 2] = yaw_table[wz_ids]
"""

if old not in text:
    raise RuntimeError("Could not find old direction/yaw target_cmd block")
text = text.replace(old, new)

# Add training-pipeline-like debug override after actions are stored in _pre_physics_step.
old = """    def _pre_physics_step(self, actions: torch.Tensor):
        self.prev_actions[:] = self.actions
        self.actions[:] = torch.clamp(actions, -10.0, 10.0)

        dt = self.cfg.sim.dt * self.cfg.decimation
"""

new = """    def _pre_physics_step(self, actions: torch.Tensor):
        self.prev_actions[:] = self.actions
        self.actions[:] = torch.clamp(actions, -10.0, 10.0)

        # Debug/probe mode:
        # Mimic a trained high-level policy by writing logits into the action tensor.
        # This does NOT bypass the avoidance action decoding path.
        # It still goes through:
        #   actions -> _select_command_from_action -> locomotion_command_w -> RSL-RL loco.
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
"""

if old not in text:
    raise RuntimeError("Could not find _pre_physics_step action assignment block")
text = text.replace(old, new)

# Extend debug print with component ids.
if "selected_vx_ids[0:8]" not in text:
    old = """                    print("  selected_direction_ids[0:8]:", self.selected_direction_ids[:8].detach().cpu().tolist())
                    print("  selected_yaw_ids[0:8]:", self.selected_yaw_ids[:8].detach().cpu().tolist())
"""
    new = """                    print("  selected_vx_ids[0:8]:", self.selected_vx_ids[:8].detach().cpu().tolist())
                    print("  selected_vy_ids[0:8]:", self.selected_vy_ids[:8].detach().cpu().tolist())
                    print("  selected_wz_ids[0:8]:", self.selected_wz_ids[:8].detach().cpu().tolist())
                    print("  selected_direction_ids[0:8]:", self.selected_direction_ids[:8].detach().cpu().tolist())
                    print("  selected_yaw_ids[0:8]:", self.selected_yaw_ids[:8].detach().cpu().tolist())
"""
    if old not in text:
        raise RuntimeError("Could not find debug selected ids block")
    text = text.replace(old, new)

p.write_text(text)
print("[OK] locomotion command and debug action override patched")
PY

echo
echo "============================================================"
echo "[5/5] Patch reset defaults and create probe scripts"
echo "============================================================"

python - <<'PY'
from pathlib import Path

p = Path("source/hisaf/hisaf/tasks/direct/go2_avoidance/go2_avoidance_env.py")
text = p.read_text()

old = """        self.selected_direction_ids[env_ids] = 0
        self.selected_yaw_ids[env_ids] = int(self.cfg.yaw_num_classes) // 2
        self.prev_selected_direction_ids[env_ids] = 0
        self.prev_selected_yaw_ids[env_ids] = int(self.cfg.yaw_num_classes) // 2
"""

new = """        self.selected_vx_ids[env_ids] = 2
        self.selected_vy_ids[env_ids] = 1
        self.selected_wz_ids[env_ids] = 1

        self.selected_direction_ids[env_ids] = 0
        self.selected_yaw_ids[env_ids] = 1
        self.prev_selected_direction_ids[env_ids] = 0
        self.prev_selected_yaw_ids[env_ids] = 1
"""

if old not in text:
    raise RuntimeError("Could not find reset selected id block")
text = text.replace(old, new)

old = """        self.selected_yaw_onehot[env_ids] = 0.0
        self.selected_yaw_onehot[env_ids, int(self.cfg.yaw_num_classes) // 2] = 1.0
"""

new = """        self.selected_yaw_onehot[env_ids] = 0.0
        self.selected_yaw_onehot[env_ids, 1] = 1.0
"""

if old not in text:
    raise RuntimeError("Could not find reset yaw onehot block")
text = text.replace(old, new)

p.write_text(text)
print("[OK] reset defaults patched")
PY

python -m py_compile "$ENV_FILE"

cat > debug_policy_to_loco_velocity_visual.sh <<'SH2'
#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf

SCENARIO="${SCENARIO:-3}"
NUM_ENVS="${NUM_ENVS:-4}"

# Component action ids:
#   vx_id: 0=-2m/s, 1=0, 2=+2m/s
#   vy_id: 0=-1m/s, 1=0, 2=+1m/s
#   wz_id: 0=-2rad/s, 1=0, 2=+2rad/s
VX_ID="${VX_ID:-2}"
VY_ID="${VY_ID:-1}"
WZ_ID="${WZ_ID:-1}"

HEADLESS=0 \
HISAF_STRICT_LOCO_LOAD=1 \
HISAF_FORCE_FORWARD_COMMAND=0 \
HISAF_DEBUG_POLICY_COMMAND=1 \
HISAF_DEBUG_VX_ID="${VX_ID}" \
HISAF_DEBUG_VY_ID="${VY_ID}" \
HISAF_DEBUG_WZ_ID="${WZ_ID}" \
HISAF_DEBUG_LOGIT=10.0 \
HISAF_LOCO_DEBUG=1 \
HISAF_LOCO_DEBUG_EVERY=30 \
HISAF_LOCO_DEBUG_MAX=600 \
bash play.sh "${SCENARIO}" "${NUM_ENVS}"
SH2

chmod +x debug_policy_to_loco_velocity_visual.sh

cat > debug_policy_to_loco_velocity_headless.sh <<'SH2'
#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf
mkdir -p tmp/loco_debug_logs

SCENARIO="${SCENARIO:-3}"
NUM_ENVS="${NUM_ENVS:-4}"
MAX_STEPS="${MAX_STEPS:-360}"

VX_ID="${VX_ID:-2}"
VY_ID="${VY_ID:-1}"
WZ_ID="${WZ_ID:-1}"

STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="tmp/loco_debug_logs/policy_to_loco_vx${VX_ID}_vy${VY_ID}_wz${WZ_ID}_s${SCENARIO}_${NUM_ENVS}env_${MAX_STEPS}steps_${STAMP}.log"

HEADLESS=1 \
HISAF_STRICT_LOCO_LOAD=1 \
HISAF_PLAY_MAX_STEPS="${MAX_STEPS}" \
HISAF_FORCE_FORWARD_COMMAND=0 \
HISAF_DEBUG_POLICY_COMMAND=1 \
HISAF_DEBUG_VX_ID="${VX_ID}" \
HISAF_DEBUG_VY_ID="${VY_ID}" \
HISAF_DEBUG_WZ_ID="${WZ_ID}" \
HISAF_DEBUG_LOGIT=10.0 \
HISAF_LOCO_DEBUG=1 \
HISAF_LOCO_DEBUG_EVERY=30 \
HISAF_LOCO_DEBUG_MAX=600 \
bash play.sh "${SCENARIO}" "${NUM_ENVS}" 2>&1 | tee "${LOG}"

echo
echo "============================================================"
echo "[HiSAF] Key policy-to-loco debug lines"
echo "LOG=${LOG}"
echo "============================================================"

grep -n \
  "HISAF_DEBUG_POLICY_COMMAND\|selected_vx_ids\|selected_vy_ids\|selected_wz_ids\|selected_direction_ids\|selected_yaw_ids\|locomotion_command_mean\|locomotion_command_0\|locomotion_desired_command_0\|locomotion_update_rate\|locomotion_action_absmax\|joint_delta_absmax\|root_lin_vel_b_mean\|adapter failed\|Traceback" \
  "${LOG}" | head -n 300 || true
SH2

chmod +x debug_policy_to_loco_velocity_headless.sh

bash -n debug_policy_to_loco_velocity_visual.sh
bash -n debug_policy_to_loco_velocity_headless.sh

echo
echo "===== verify action cfg ====="
grep -n \
  "action_space =\\|vx_num_classes\\|vy_num_classes\\|yaw_num_classes\\|base_command_vx\\|max_command_vx\\|max_command_vy\\|max_command_wz" \
  "$ENV_FILE" | head -n 40

echo
echo "===== verify debug override ====="
grep -n \
  "HISAF_DEBUG_POLICY_COMMAND\\|selected_vx_ids\\|def _get_vx_table\\|def _select_command_from_action" \
  "$ENV_FILE" | head -n 80

echo
echo "[OK] 3x3x3 action and policy-to-loco probe patch complete"
