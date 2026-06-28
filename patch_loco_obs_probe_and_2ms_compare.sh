#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf

ADAPTER="source/hisaf/hisaf/locomotion/go2_locomotion_adapter.py"

STAMP="$(date +%Y%m%d_%H%M%S)"
BK="tmp/patch_backups/loco_obs_probe_2ms_compare_${STAMP}"
mkdir -p "$BK"
cp -av "$ADAPTER" "$BK/go2_locomotion_adapter.py.bak"

echo "============================================================"
echo "[1/3] Patch locomotion adapter obs debug"
echo "============================================================"

python - <<'PY'
from pathlib import Path

p = Path("source/hisaf/hisaf/locomotion/go2_locomotion_adapter.py")
text = p.read_text()

if "HISAF_LOCO_OBS_DEBUG" not in text:
    text = text.replace(
        "import torch\n",
        "import os\nimport torch\n",
        1,
    )

old = """        obs_tensor = build_isaaclab_go2_flat_obs(robot, locomotion_command_b, last_action)

        # New IsaacLab/RSL-RL ActorCritic stores obs_groups and expects a TensorDict
"""

new = """        obs_tensor = build_isaaclab_go2_flat_obs(robot, locomotion_command_b, last_action)

        if os.environ.get("HISAF_LOCO_OBS_DEBUG", "0") == "1":
            if not hasattr(self, "_obs_debug_counter"):
                self._obs_debug_counter = 0
            every = int(os.environ.get("HISAF_LOCO_OBS_DEBUG_EVERY", "30"))
            max_print = int(os.environ.get("HISAF_LOCO_OBS_DEBUG_MAX", "240"))
            if self._obs_debug_counter < max_print and self._obs_debug_counter % max(every, 1) == 0:
                try:
                    o0 = obs_tensor[0].detach().cpu()
                    cmd0 = locomotion_command_b[0].detach().cpu()
                    la0 = last_action[0].detach().cpu()
                    print("[HiSAF][LOCO_OBS_DEBUG]")
                    print("  obs_shape:", tuple(obs_tensor.shape))
                    print("  command_b_0:", cmd0.tolist())
                    print("  obs_0_all:", o0.tolist())
                    print("  obs_0_base_lin_vel:", o0[0:3].tolist())
                    print("  obs_0_base_ang_vel:", o0[3:6].tolist())
                    print("  obs_0_projected_gravity:", o0[6:9].tolist())
                    print("  obs_0_command_slice_9_12:", o0[9:12].tolist())
                    print("  obs_0_joint_pos_slice_12_24:", o0[12:24].tolist())
                    print("  obs_0_joint_vel_slice_24_36:", o0[24:36].tolist())
                    print("  obs_0_last_action_slice_36_48:", o0[36:48].tolist())
                    print("  last_action_0:", la0.tolist())
                except Exception as exc:
                    print("[HiSAF][LOCO_OBS_DEBUG][WARN]", repr(exc))
            self._obs_debug_counter += 1

        # New IsaacLab/RSL-RL ActorCritic stores obs_groups and expects a TensorDict
"""

if old not in text:
    raise RuntimeError("Could not find obs_tensor block in adapter act()")
text = text.replace(old, new)

p.write_text(text)
print("[OK] patched locomotion obs debug")
PY

python -m py_compile "$ADAPTER"

echo
echo "============================================================"
echo "[2/3] Create 2m/s compare script"
echo "============================================================"

cat > debug_loco_2ms_compare_headless.sh <<'SH2'
#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf
mkdir -p tmp/loco_debug_logs

SCENARIO="${SCENARIO:-3}"
NUM_ENVS="${NUM_ENVS:-4}"
MAX_STEPS="${MAX_STEPS:-420}"
STAMP="$(date +%Y%m%d_%H%M%S)"

POLICY_LOG="tmp/loco_debug_logs/compare_2ms_policy_to_loco_s${SCENARIO}_${NUM_ENVS}env_${MAX_STEPS}steps_${STAMP}.log"
FORCE_LOG="tmp/loco_debug_logs/compare_2ms_force_forward_s${SCENARIO}_${NUM_ENVS}env_${MAX_STEPS}steps_${STAMP}.log"

echo "============================================================"
echo "[1/2] policy-to-loco path: action logits -> [2,0,0]"
echo "============================================================"

HEADLESS=1 \
HISAF_SKIP_CHECKPOINT_LOAD=1 \
HISAF_STRICT_LOCO_LOAD=1 \
HISAF_PLAY_MAX_STEPS="${MAX_STEPS}" \
HISAF_FORCE_FORWARD_COMMAND=0 \
HISAF_DEBUG_POLICY_COMMAND=1 \
HISAF_DEBUG_VX_ID=2 \
HISAF_DEBUG_VY_ID=1 \
HISAF_DEBUG_WZ_ID=1 \
HISAF_DEBUG_LOGIT=10.0 \
HISAF_LOCO_DEBUG=1 \
HISAF_LOCO_DEBUG_EVERY=30 \
HISAF_LOCO_DEBUG_MAX=600 \
HISAF_LOCO_OBS_DEBUG=1 \
HISAF_LOCO_OBS_DEBUG_EVERY=60 \
HISAF_LOCO_OBS_DEBUG_MAX=360 \
bash play.sh "${SCENARIO}" "${NUM_ENVS}" 2>&1 | tee "${POLICY_LOG}"

echo "============================================================"
echo "[2/2] force-forward path: directly publish [2,0,0]"
echo "============================================================"

HEADLESS=1 \
HISAF_SKIP_CHECKPOINT_LOAD=1 \
HISAF_STRICT_LOCO_LOAD=1 \
HISAF_PLAY_MAX_STEPS="${MAX_STEPS}" \
HISAF_FORCE_FORWARD_COMMAND=1 \
HISAF_FORCE_VX=2.0 \
HISAF_FORCE_VY=0.0 \
HISAF_FORCE_WZ=0.0 \
HISAF_LOCO_DEBUG=1 \
HISAF_LOCO_DEBUG_EVERY=30 \
HISAF_LOCO_DEBUG_MAX=600 \
HISAF_LOCO_OBS_DEBUG=1 \
HISAF_LOCO_OBS_DEBUG_EVERY=60 \
HISAF_LOCO_OBS_DEBUG_MAX=360 \
bash play.sh "${SCENARIO}" "${NUM_ENVS}" 2>&1 | tee "${FORCE_LOG}"

echo
echo "============================================================"
echo "[HiSAF] Compare summary"
echo "POLICY_LOG=${POLICY_LOG}"
echo "FORCE_LOG=${FORCE_LOG}"
echo "============================================================"

grep -n \
  "HISAF_DEBUG_POLICY_COMMAND\\|HISAF_FORCE_FORWARD_COMMAND\\|selected_vx_ids\\|selected_vy_ids\\|selected_wz_ids\\|locomotion_command_0\\|locomotion_desired_command_0\\|command_b_0\\|obs_0_command_slice_9_12\\|obs_0_last_action_slice_36_48\\|locomotion_action_absmax\\|joint_delta_absmax\\|root_lin_vel_b_mean" \
  "${POLICY_LOG}" "${FORCE_LOG}" | head -n 500 || true
SH2

chmod +x debug_loco_2ms_compare_headless.sh
bash -n debug_loco_2ms_compare_headless.sh

echo
echo "============================================================"
echo "[3/3] Verify"
echo "============================================================"
grep -n "HISAF_LOCO_OBS_DEBUG\\|obs_0_command_slice_9_12\\|last_action_slice" "$ADAPTER"
echo "[OK] obs probe and compare script ready"
