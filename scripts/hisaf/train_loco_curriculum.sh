#!/usr/bin/env bash
# Go2 flat locomotion command-speed curriculum (1 -> 2 [-> 3] m/s).
# Stage 1 trains from scratch; later stages warm-start POLICY weights and RESET the
# optimizer (policy-only wrapper => runner.load(..., load_optimizer=False)) -- this is
# what prevents the stage-transition blow-up. Self-collision is already enabled in the
# base env cfg, so every stage trains with it.
set -euo pipefail
cd "$(cd "$(dirname "$0")"/../.. && pwd)"   # scripts/hisaf/ -> repo root

ITERS="${ITERS:-3000}"       # per-stage iterations (prev recipe: 2000; upper option: 5000)
NUM_ENVS="${NUM_ENVS:-4096}"
SEED="${SEED:-42}"
STAGES="${STAGES:-1 2}"      # m/s stages; set STAGES="1 2 3" to also train 3 m/s
EXP="hisaf_go2_flat_locomotion_basic"
LOGDIR="logs/rsl_rl/${EXP}"
REG="scripts/rsl_rl/train_with_hisaf_tasks.py"
POL="scripts/rsl_rl/train_with_hisaf_tasks_policy_only.py"

newest_run() {
  local d
  d="$(find "${LOGDIR}" -mindepth 1 -maxdepth 1 -type d -printf '%T@ %p\n' 2>/dev/null \
        | sort -nr | head -n1 | cut -d' ' -f2-)"
  [ -n "${d:-}" ] && basename "${d}" || true
}

prev=""
for S in ${STAGES}; do
  TASK="Isaac-HiSAF-Go2-Flat-Locomotion-Basic-${S}ms-v0"
  echo "==== [CURRICULUM] stage ${S} m/s | task=${TASK} | iters=${ITERS} ===="
  if [ -z "${prev}" ]; then
    python "${REG}" --task "${TASK}" --num_envs "${NUM_ENVS}" \
      --max_iterations "${ITERS}" --headless --seed "${SEED}"
  else
    python "${POL}" --task "${TASK}" --num_envs "${NUM_ENVS}" \
      --max_iterations "${ITERS}" --headless --seed "${SEED}" \
      --resume --load_run "${prev}" --checkpoint "model_.*.pt"
  fi
  prev="$(newest_run)"
  echo "==== [CURRICULUM] stage ${S} m/s done | run=${prev} ===="
done
echo "==== [CURRICULUM] ALL DONE | final run dir = ${LOGDIR}/${prev} ===="
