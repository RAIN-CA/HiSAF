# source 后使用: resolve_ckpt <key>   (从 key_checkpoints.csv 取真实路径,取不到就报错)
resolve_ckpt() {
  local key="$1" mf="${KEY_CKPT_CSV:-configs/eval/key_checkpoints.csv}"
  [ -f "$mf" ] || { echo "[resolve_ckpt] 清单不存在: $mf (先跑 prepare_key_checkpoints.py)" >&2; return 1; }
  local p; p=$(awk -F, -v k="$key" 'NR>1 && $1==k {print $2}' "$mf")
  [ -n "$p" ] || { echo "[resolve_ckpt] 未知 key: $key" >&2; return 1; }
  [ -f "$p" ] || { echo "[resolve_ckpt] key=$key 的 checkpoint 缺失: $p" >&2; return 1; }
  echo "$p"
}
