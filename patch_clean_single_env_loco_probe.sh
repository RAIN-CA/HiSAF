#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf

ENV_FILE="source/hisaf/hisaf/tasks/direct/go2_avoidance/go2_avoidance_env.py"

STAMP="$(date +%Y%m%d_%H%M%S)"
BK="tmp/patch_backups/clean_single_env_loco_probe_${STAMP}"
mkdir -p "$BK"
cp -av "$ENV_FILE" "$BK/go2_avoidance_env.py.bak"

echo "============================================================"
echo "[1/3] Patch debug print: show env0 speed and force-forward clarity"
echo "============================================================"

python - <<'PY'
from pathlib import Path

p = Path("source/hisaf/hisaf/tasks/direct/go2_avoidance/go2_avoidance_env.py")
text = p.read_text()

# In force-forward debug mode, make desired command match the actual command to avoid misleading logs.
old = '''            self.locomotion_command_w.zero_()
            self.locomotion_command_w[:, 0] = float(self.cfg.base_command_vx)
            self.locomotion_command_w[:, 1] = 0.0
            self.locomotion_command_w[:, 2] = 0.0
            self.locomotion_command_publish_timer[:] = publish_interval
            self.locomotion_command_update_mask[:] = False
'''
new = '''            self.locomotion_command_w.zero_()
            self.locomotion_command_w[:, 0] = float(self.cfg.base_command_vx)
            self.locomotion_command_w[:, 1] = 0.0
            self.locomotion_command_w[:, 2] = 0.0

            # Keep debug fields consistent with the actual bypassed command.
            self.locomotion_desired_command_w[:] = self.locomotion_command_w
            self.selected_vx_ids[:] = 2
            self.selected_vy_ids[:] = 1
            self.selected_wz_ids[:] = 1
            self.selected_direction_ids[:] = 0
            self.selected_yaw_ids[:] = 1

            self.locomotion_command_publish_timer[:] = publish_interval
            self.locomotion_command_update_mask[:] = False
'''
if old not in text:
    print("[WARN] force-forward block not found exactly; skip that part")
else:
    text = text.replace(old, new)

# Add env0 velocity/root pose debug after mean velocity prints.
old = '''                    print("  root_lin_vel_b_mean:", self.robot.data.root_lin_vel_b.mean(dim=0).detach().cpu().tolist())
                    print("  root_ang_vel_b_mean:", self.robot.data.root_ang_vel_b.mean(dim=0).detach().cpu().tolist())
'''
new = '''                    print("  root_lin_vel_b_mean:", self.robot.data.root_lin_vel_b.mean(dim=0).detach().cpu().tolist())
                    print("  root_ang_vel_b_mean:", self.robot.data.root_ang_vel_b.mean(dim=0).detach().cpu().tolist())
                    print("  root_lin_vel_b_0:", self.robot.data.root_lin_vel_b[0].detach().cpu().tolist())
                    print("  root_ang_vel_b_0:", self.robot.data.root_ang_vel_b[0].detach().cpu().tolist())
                    print("  root_pos_w_0:", self.robot.data.root_pos_w[0].detach().cpu().tolist())
'''
if old not in text:
    print("[WARN] root velocity debug block not found exactly; skip that part")
else:
    text = text.replace(old, new)

p.write_text(text)
print("[OK] clean debug print patched")
PY

python -m py_compile "$ENV_FILE"

echo
echo "============================================================"
echo "[2/3] Create clean single-env no-obstacle probe scripts"
echo "============================================================"

cat > debug_clean_loco_single_env_headless.sh <<'SH2'
#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf
mkdir -p tmp/loco_debug_logs

MODE="${MODE:-policy}"   # policy or force
SCENARIO="${SCENARIO:-0}"
NUM_ENVS="${NUM_ENVS:-1}"
MAX_STEPS="${MAX_STEPS:-600}"

VX_ID="${VX_ID:-2}"
VY_ID="${VY_ID:-1}"
WZ_ID="${WZ_ID:-1}"

STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="tmp/loco_debug_logs/clean_single_${MODE}_vx${VX_ID}_vy${VY_ID}_wz${WZ_ID}_s${SCENARIO}_${NUM_ENVS}env_${MAX_STEPS}steps_${STAMP}.log"

if [ "${MODE}" = "force" ]; then
  FORCE=1
  DEBUG_POLICY=0
else
  FORCE=0
  DEBUG_POLICY=1
fi

HEADLESS=1 \
HISAF_SKIP_CHECKPOINT_LOAD=1 \
HISAF_STRICT_LOCO_LOAD=1 \
HISAF_PLAY_MAX_STEPS="${MAX_STEPS}" \
HISAF_FORCE_FORWARD_COMMAND="${FORCE}" \
HISAF_DEBUG_POLICY_COMMAND="${DEBUG_POLICY}" \
HISAF_DEBUG_VX_ID="${VX_ID}" \
HISAF_DEBUG_VY_ID="${VY_ID}" \
HISAF_DEBUG_WZ_ID="${WZ_ID}" \
HISAF_DEBUG_LOGIT=10.0 \
HISAF_LOCO_DEBUG=1 \
HISAF_LOCO_DEBUG_EVERY=30 \
HISAF_LOCO_DEBUG_MAX=900 \
HISAF_LOCO_OBS_DEBUG=1 \
HISAF_LOCO_OBS_DEBUG_EVERY=120 \
HISAF_LOCO_OBS_DEBUG_MAX=900 \
bash play.sh "${SCENARIO}" "${NUM_ENVS}" 2>&1 | tee "${LOG}"

echo
echo "============================================================"
echo "[HiSAF] Clean single-env key lines"
echo "LOG=${LOG}"
echo "============================================================"

grep -n \
  "HISAF_DEBUG_POLICY_COMMAND\\|HISAF_FORCE_FORWARD_COMMAND\\|selected_vx_ids\\|selected_vy_ids\\|selected_wz_ids\\|locomotion_command_0\\|locomotion_desired_command_0\\|command_b_0\\|obs_0_command_slice_9_12\\|locomotion_action_absmax\\|joint_delta_absmax\\|root_lin_vel_b_mean\\|root_lin_vel_b_0\\|root_ang_vel_b_0\\|root_pos_w_0\\|adapter failed\\|Traceback" \
  "${LOG}" | head -n 600 || true
SH2

chmod +x debug_clean_loco_single_env_headless.sh

cat > debug_clean_loco_single_env_visual.sh <<'SH2'
#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf

MODE="${MODE:-policy}"   # policy or force
SCENARIO="${SCENARIO:-0}"
NUM_ENVS="${NUM_ENVS:-1}"

VX_ID="${VX_ID:-2}"
VY_ID="${VY_ID:-1}"
WZ_ID="${WZ_ID:-1}"

if [ "${MODE}" = "force" ]; then
  FORCE=1
  DEBUG_POLICY=0
else
  FORCE=0
  DEBUG_POLICY=1
fi

HEADLESS=0 \
HISAF_SKIP_CHECKPOINT_LOAD=1 \
HISAF_STRICT_LOCO_LOAD=1 \
HISAF_FORCE_FORWARD_COMMAND="${FORCE}" \
HISAF_DEBUG_POLICY_COMMAND="${DEBUG_POLICY}" \
HISAF_DEBUG_VX_ID="${VX_ID}" \
HISAF_DEBUG_VY_ID="${VY_ID}" \
HISAF_DEBUG_WZ_ID="${WZ_ID}" \
HISAF_DEBUG_LOGIT=10.0 \
HISAF_LOCO_DEBUG=1 \
HISAF_LOCO_DEBUG_EVERY=30 \
HISAF_LOCO_DEBUG_MAX=900 \
HISAF_LOCO_OBS_DEBUG=1 \
HISAF_LOCO_OBS_DEBUG_EVERY=120 \
HISAF_LOCO_OBS_DEBUG_MAX=900 \
bash play.sh "${SCENARIO}" "${NUM_ENVS}"
SH2

chmod +x debug_clean_loco_single_env_visual.sh

bash -n debug_clean_loco_single_env_headless.sh
bash -n debug_clean_loco_single_env_visual.sh

echo
echo "============================================================"
echo "[3/3] Verify"
echo "============================================================"
grep -n "root_lin_vel_b_0\\|root_pos_w_0\\|selected_vx_ids\\[\\:\\]" "$ENV_FILE" | head -n 50
echo "[OK] clean single-env probe ready"
