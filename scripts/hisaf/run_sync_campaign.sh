# 同步遭遇协议全战役 (无shebang, bash 调用; 需 env_isaaclab; ~6.5 h): 所有系统 x {std,fast,vfast} -> $OUT_ROOT
# 协议: TASKFAM_SUFFIX=Sync, mover 在标称 1.9 m/s 机器人距 P 还差 d~U[AHEAD_MIN,AHEAD_MAX] m 时穿过 P (默认 0..2 m)
set -uo pipefail
python -c "import sys; assert 'env_isaaclab' in sys.executable, '[ABORT] run inside conda env_isaaclab'" || exit 1
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../.."
export OUT_ROOT="${OUT_ROOT:-outputs/eval_sync}" TASKFAM_SUFFIX=Sync
export HISAF_SYNC_AHEAD_MIN="${HISAF_SYNC_AHEAD_MIN:-0.0}" HISAF_SYNC_AHEAD_MAX="${HISAF_SYNC_AHEAD_MAX:-2.0}"
LOG="$OUT_ROOT/campaign_log.txt"; mkdir -p "$OUT_ROOT"
SEEDS_TRAIN="${SEEDS_TRAIN:-42 43 44 45 46}"
echo "===== $(date '+%F %T') campaign start: root=$OUT_ROOT ahead=[$HISAF_SYNC_AHEAD_MIN,$HISAF_SYNC_AHEAD_MAX] seeds=[$SEEDS_TRAIN] =====" | tee -a "$LOG"
have () { local d; d=$(ls -d "$OUT_ROOT/$1_matrix_"* 2>/dev/null | head -1); [ -n "$d" ] && [ "$(ls "$d"/json/*.json 2>/dev/null | wc -l)" -ge 9 ]; }
resume_dir () { ls -d "$OUT_ROOT/$1_matrix_"* 2>/dev/null | head -1; }   # incomplete dir to continue (harness skips finished cells)
run_x () {  # v8full via the x-harness; $1 = TAG, rest = extra env
  local tag=$1; shift
  if have "v8full_$tag"; then echo "skip v8full $tag" | tee -a "$LOG"; return; fi
  echo "== $(date '+%F %T') v8full $tag $*" >> "$LOG"
  local rd; rd=$(resume_dir "v8full_$tag"); [ -n "$rd" ] && echo "resume $rd" | tee -a "$LOG"
  env "$@" ${rd:+OUT="$rd"} TAG="$tag" EVAL_ENTRY=scripts/skrl/eval_baseline.py MODEL=v8full bash scripts/hisaf/run_v8_matrix_x.sh 2>&1 | grep -E "V8 v8full|>>> done" | tee -a "$LOG"
}
run_b () {  # baselines via run_baseline_matrix.sh; $1 = MODEL, $2 = TAG, rest = extra env
  local model=$1 tag=$2; shift 2
  if have "${model}_$tag"; then echo "skip $model $tag" | tee -a "$LOG"; return; fi
  echo "== $(date '+%F %T') $model $tag $*" >> "$LOG"
  local rd; rd=$(resume_dir "${model}_$tag"); [ -n "$rd" ] && echo "resume $rd" | tee -a "$LOG"
  env "$@" ${rd:+OUT="$rd"} MODEL="$model" TAG="$tag" bash scripts/hisaf/run_baseline_matrix.sh 2>&1 | grep -E "\(this run\)|>>> done" | tee -a "$LOG"
}
for tier in "std 0.9 1.9" "fast 1.9 2.5" "vfast 2.5 3.2"; do
  set -- $tier; T=$1; export SPEED_MIN=$2 SPEED_MAX=$3
  for sd in $SEEDS_TRAIN; do
    run_x "${T}_s${sd}" SEED_TRAIN=$sd
    run_b c2ray "${T}_s${sd}" SEED_TRAIN=$sd
  done
  for sp in 2.0 1.2 0.8; do run_b reasan "${T}_spd${sp}" HISAF_REASAN_CMD_SPEED=$sp STEPS=1600; done
  run_b apf "$T" HISAF_APF_RHO0=2.0 HISAF_APF_KREP=2.0 HISAF_APF_TAHEAD=0.5
  run_b vo "$T" HISAF_VO_TAU=3.0 HISAF_VO_MARGIN=0.10
  run_b noadapter "$T"
done
echo "===== $(date '+%F %T') campaign done =====" | tee -a "$LOG"
python3 scripts/hisaf/tables/v8_sync_table.py | tee -a "$LOG"
