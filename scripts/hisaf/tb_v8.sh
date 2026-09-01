# V8 专属 TensorBoard (无shebang, 用 bash 调用): 汇聚所有 *_v8_* run 软链后启动
# 用法: bash scripts/hisaf/tb_v8.sh [端口, 默认6008]
set -uo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../.."
PORT="${1:-6008}"
SRC="logs/skrl/hisaf_go2_avoidance_direct"
DST="logs/tb_v8"
mkdir -p "$DST"
for d in "$SRC"/*_v8_*/; do
  [ -d "$d" ] || continue
  b="$(basename "$d")"
  ln -sfn "$(pwd)/$SRC/$b" "$DST/$b"
done
echo "[TB] 已汇聚 $(ls -1 "$DST" | wc -l) 个 v8 run -> $DST"
ls -1 "$DST"
tensorboard --logdir "$DST" --port "$PORT" --bind_all
