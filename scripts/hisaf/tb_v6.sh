# V6 专属 TensorBoard (无shebang, 用 bash 调用): 汇聚所有 *_v6_* run 软链后启动
# 用法: bash scripts/hisaf/tb_v6.sh [端口, 默认6007]
set -uo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../.."
PORT="${1:-6007}"
SRC="logs/skrl/hisaf_go2_avoidance_direct"
DST="logs/tb_v6"
mkdir -p "$DST"
for d in "$SRC"/*_v6_*/ "$SRC"/*_v61_*/; do
  [ -d "$d" ] || continue
  b="$(basename "$d")"
  ln -sfn "$(pwd)/$SRC/$b" "$DST/$b"
done
echo "[TB] 已汇聚 $(ls -1 "$DST" | wc -l) 个 v6 run -> $DST"
ls -1 "$DST"
tensorboard --logdir "$DST" --port "$PORT" --bind_all
