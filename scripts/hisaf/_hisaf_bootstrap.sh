# HiSAF 路径引导——从当前脚本所在目录向上查找 hisaf_paths.env,不依赖调用时的cwd
_hisaf_find_paths_env() {
  local dir
  dir="$(cd "$(dirname "${BASH_SOURCE[1]:-${BASH_SOURCE[0]}}")" && pwd)"
  while [ "$dir" != "/" ]; do
    if [ -f "$dir/hisaf_paths.env" ]; then
      echo "$dir/hisaf_paths.env"
      return 0
    fi
    dir="$(dirname "$dir")"
  done
  return 1
}

HISAF_PATHS_ENV="$(_hisaf_find_paths_env)"
if [ -z "${HISAF_PATHS_ENV}" ]; then
  echo "[ERROR] hisaf_paths.env not found (searched upward from script location)" >&2
  exit 1
fi
# shellcheck source=/dev/null
source "${HISAF_PATHS_ENV}"

if [ -z "${HISAF_ROOT:-}" ] || [ -z "${ISAACLAB_ROOT:-}" ]; then
  echo "[ERROR] HISAF_ROOT / ISAACLAB_ROOT not set after sourcing ${HISAF_PATHS_ENV}" >&2
  exit 1
fi

cd "${HISAF_ROOT}"
