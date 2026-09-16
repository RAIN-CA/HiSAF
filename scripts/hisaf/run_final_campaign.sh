# HiSAF 终版评估战役 (无shebang, bash 调用; 需 env_isaaclab; ~19 h; 可断点续跑)
# 统一协议: 遭遇同步 U[0,2] (TASKFAM_SUFFIX=Sync, ahead 0..2 m), 三档障碍速度 std 0.9-1.9 / fast 1.9-2.5 / vfast 2.5-3.2
# 目录: outputs/final_20260910/<类别>/<model>__<tier>__<条件>__s<训练种子>/  (每个目录含 SETTING.txt + json/ + logs/)
#   01_main_systems     所有系统 x 3 档 (v8full/c2ray/absray 各 5 训练种子; reasan@2.0/1.6/1.2/0.8; apf; vo; noadapter)
#   02_ablations        v8noroll (3 种子) / v8norisk / v8godview (各 1 种子) x 3 档
#   03_speed_variants   v8full / c2ray @ vx1.6, vx1.2 (3 种子), std 档
#   04_latency          v8full / c2ray seed42, std 档: d=5/10/25, h=d=5/10/25 (20 ms 步)
#   05_corruption       v8full / c2ray seed42, std 档: noise 0.10 / 0.25 m, dropout 0.3
#   06_protocol_checks  noadapter: 未同步 x 3 档 (遭遇伪象), 协议 A (ahead 0) x 3 档 (遭遇率探针)
set -uo pipefail
python -c "import sys; assert 'env_isaaclab' in sys.executable, '[ABORT] run inside conda env_isaaclab'" || exit 1
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../.."
ROOT="${ROOT:-outputs/final_20260910}"; LOG="$ROOT/campaign_log.txt"; mkdir -p "$ROOT"
export TASKFAM_SUFFIX=Sync HISAF_SYNC_AHEAD_MIN=0.0 HISAF_SYNC_AHEAD_MAX=2.0
unset HISAF_EVAL_ACTION_DELAY ACTION_HOLD HISAF_V8_LIDAR_NOISE_STD HISAF_V8_LIDAR_DROPOUT HISAF_RAY_NOISE_STD HISAF_RAY_DROPOUT HISAF_EVAL_RA_FILTER OUT_ROOT EXTRA_HYDRA 2>/dev/null || true
tier_range () { case "$1" in std) echo "0.9 1.9";; fast) echo "1.9 2.5";; vfast) echo "2.5 3.2";; esac; }
done_dir () { [ "$(ls "$1"/json/*.json 2>/dev/null | wc -l)" -ge 9 ]; }
echo "===== $(date '+%F %T') final campaign start root=$ROOT =====" | tee -a "$LOG"
# run <category> <model> <tier> <name-suffix> <extra env...>   (model in v8*: x-harness; else baseline harness)
run () {
  local cat=$1 model=$2 tier=$3 suf=$4; shift 4
  local out="$ROOT/$cat/${model}__${tier}${suf:+__$suf}"
  if done_dir "$out"; then echo "skip  $out" | tee -a "$LOG"; return; fi
  mkdir -p "$out"; local r; r=$(tier_range "$tier")
  echo "model=$model tier=$tier speed=[$r] protocol=${TASKFAM_SUFFIX:-nosync} ahead=[${HISAF_SYNC_AHEAD_MIN},${HISAF_SYNC_AHEAD_MAX}] extra=[$*] date=$(date '+%F %T')" > "$out/SETTING.txt"
  echo "== $(date '+%F %T') $out  [$*]" | tee -a "$LOG"
  case "$model" in
    v8*) env "$@" SPEED_MIN=${r% *} SPEED_MAX=${r#* } OUT="$out" TAG=final EVAL_ENTRY=scripts/skrl/eval_baseline.py MODEL="$model" bash scripts/hisaf/run_v8_matrix_x.sh 2>&1 | grep -E "^V8 |>>> done|unbound|ERR|ABORT" | tee -a "$LOG" ;;
    *)   env "$@" SPEED_MIN=${r% *} SPEED_MAX=${r#* } OUT="$out" TAG=final MODEL="$model" bash scripts/hisaf/run_baseline_matrix.sh 2>&1 | grep -E "\(this run\)|>>> done|ABORT" | tee -a "$LOG" ;;
  esac
}
APF="HISAF_APF_RHO0=2.0 HISAF_APF_KREP=2.0 HISAF_APF_TAHEAD=0.5"; VO="HISAF_VO_TAU=3.0 HISAF_VO_MARGIN=0.10"
for tier in std fast vfast; do
  for sd in 42 43 44 45 46; do
    run 01_main_systems v8full "$tier" "s$sd" SEED_TRAIN=$sd
    run 01_main_systems c2ray  "$tier" "s$sd" SEED_TRAIN=$sd
    run 01_main_systems absray "$tier" "s$sd" SEED_TRAIN=$sd HISAF_RA_EPS=0.0
  done
  for sp in 2.0 1.6 1.2 0.8; do run 01_main_systems reasan "$tier" "spd$sp" HISAF_REASAN_CMD_SPEED=$sp STEPS=1600; done
  run 01_main_systems apf "$tier" "" $APF
  run 01_main_systems vo  "$tier" "" $VO
  run 01_main_systems noadapter "$tier" ""
  for sd in 42 43 44 45 46; do run 02_ablations v8noroll "$tier" "s$sd" SEED_TRAIN=$sd; done
  run 02_ablations v8norisk  "$tier" "s42" SEED_TRAIN=42
  run 02_ablations v8godview "$tier" "s42" SEED_TRAIN=42
done
for sd in 42 43 44; do for vx in 1.6 1.2; do
  run 03_speed_variants v8full std "vx${vx}__s$sd" SEED_TRAIN=$sd STEPS=1600 EXTRA_HYDRA="env.max_command_vx=$vx"
  run 03_speed_variants c2ray  std "vx${vx}__s$sd" SEED_TRAIN=$sd STEPS=1600 EXTRA_HYDRA="env.max_command_vx=$vx"
done; done
for m in v8full c2ray; do
  for d in 5 10 25; do run 04_latency $m std "d${d}__s42" SEED_TRAIN=42 HISAF_EVAL_ACTION_DELAY=$d; done
  for hd in 5 10 25; do run 04_latency $m std "h${hd}d${hd}__s42" SEED_TRAIN=42 ACTION_HOLD=$hd HISAF_EVAL_ACTION_DELAY=$hd; done
done
for cfg in "0.10 0.0" "0.25 0.0" "0.0 0.3"; do set -- $cfg
  run 05_corruption v8full std "noise${1}_drop${2}__s42" SEED_TRAIN=42 HISAF_V8_LIDAR_NOISE_STD=$1 HISAF_V8_LIDAR_DROPOUT=$2
  run 05_corruption c2ray  std "noise${1}_drop${2}__s42" SEED_TRAIN=42 HISAF_RAY_NOISE_STD=$1 HISAF_RAY_DROPOUT=$2
done
for tier in std fast vfast; do
  ( export TASKFAM_SUFFIX=""; run 06_protocol_checks noadapter "$tier" "nosync" )
  ( export HISAF_SYNC_AHEAD_MAX=0.0; run 06_protocol_checks noadapter "$tier" "protoA" )
done
echo "===== $(date '+%F %T') final campaign done =====" | tee -a "$LOG"
find "$ROOT" -name "*.json" -path "*/json/*" | wc -l | sed 's/^/json cells: /' | tee -a "$LOG"
