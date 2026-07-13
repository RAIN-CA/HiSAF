#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

EXPECTED_CONDA_ENV="${EXPECTED_CONDA_ENV:-env_isaaclab}"
ALLOW_ANY_CONDA_ENV="${ALLOW_ANY_CONDA_ENV:-0}"
DRY_RUN="${DRY_RUN:-0}"

INSTALL_RUNTIME="${INSTALL_RUNTIME:-1}"
INSTALL_TORCH="${INSTALL_TORCH:-0}"
INSTALL_LOCAL_HISAF="${INSTALL_LOCAL_HISAF:-1}"
INSTALL_PRIVATE_OPTIONAL="${INSTALL_PRIVATE_OPTIONAL:-0}"

VERIFY_IMPORTS="${VERIFY_IMPORTS:-1}"
CHECK_ISAAC_IMPORTS="${CHECK_ISAAC_IMPORTS:-0}"
CHECK_ENV_REGISTRY="${CHECK_ENV_REGISTRY:-0}"

PYTHON_BIN="${PYTHON_BIN:-python}"

run() {
  echo "+ $*"
  if [ "$DRY_RUN" != "1" ]; then
    "$@"
  fi
}

echo "============================================================"
echo "[HiSAF] setup_project_dependencies.sh"
echo "============================================================"
echo "PWD=$(pwd)"
echo "PYTHON_BIN=$PYTHON_BIN"
echo "CONDA_DEFAULT_ENV=${CONDA_DEFAULT_ENV:-<unset>}"
echo "EXPECTED_CONDA_ENV=$EXPECTED_CONDA_ENV"
echo "ALLOW_ANY_CONDA_ENV=$ALLOW_ANY_CONDA_ENV"
echo "DRY_RUN=$DRY_RUN"
echo
echo "INSTALL_RUNTIME=$INSTALL_RUNTIME"
echo "INSTALL_TORCH=$INSTALL_TORCH"
echo "INSTALL_LOCAL_HISAF=$INSTALL_LOCAL_HISAF"
echo "INSTALL_PRIVATE_OPTIONAL=$INSTALL_PRIVATE_OPTIONAL"
echo "VERIFY_IMPORTS=$VERIFY_IMPORTS"
echo "CHECK_ISAAC_IMPORTS=$CHECK_ISAAC_IMPORTS"
echo "CHECK_ENV_REGISTRY=$CHECK_ENV_REGISTRY"
echo "============================================================"

if [ "${CONDA_DEFAULT_ENV:-}" != "$EXPECTED_CONDA_ENV" ] && [ "$ALLOW_ANY_CONDA_ENV" != "1" ]; then
  echo "[ERROR] Expected conda env '$EXPECTED_CONDA_ENV', got '${CONDA_DEFAULT_ENV:-<unset>}'." >&2
  echo "Activate the intended env first, or run with ALLOW_ANY_CONDA_ENV=1." >&2
  exit 1
fi

run "$PYTHON_BIN" --version
run "$PYTHON_BIN" -m pip --version

if [ "$INSTALL_RUNTIME" = "1" ]; then
  run "$PYTHON_BIN" -m pip install -r requirements/hisaf_project_runtime.txt
fi

if [ "$INSTALL_TORCH" = "1" ]; then
  run "$PYTHON_BIN" -m pip install \
    -r requirements/hisaf_project_torch_cuda128_optional.txt \
    --index-url https://download.pytorch.org/whl/cu128
else
  echo "[SKIP] INSTALL_TORCH=0; assuming torch is provided by IsaacLab/remote env."
fi

if [ "$INSTALL_LOCAL_HISAF" = "1" ]; then
  if [ ! -f source/hisaf/setup.py ]; then
    echo "[ERROR] source/hisaf/setup.py not found. Run this from the HiSAF repo root." >&2
    exit 1
  fi
  run "$PYTHON_BIN" -m pip install -e source/hisaf
fi

if [ "$INSTALL_PRIVATE_OPTIONAL" = "1" ]; then
  run "$PYTHON_BIN" -m pip install -r requirements/hisaf_project_private_git_optional.txt
else
  echo "[SKIP] INSTALL_PRIVATE_OPTIONAL=0; not installing AsyncViLLA / CoPilot-MambaNav."
fi

if [ "$VERIFY_IMPORTS" = "1" ]; then
  VERIFY_ARGS=()
  if [ "$CHECK_ISAAC_IMPORTS" = "1" ]; then
    VERIFY_ARGS+=("--check-isaac")
  fi
  if [ "$CHECK_ENV_REGISTRY" = "1" ]; then
    VERIFY_ARGS+=("--check-env-registry")
  fi
  run "$PYTHON_BIN" scripts/hisaf/verify_project_dependencies.py "${VERIFY_ARGS[@]}"
fi

echo "============================================================"
echo "[OK] HiSAF project dependency setup completed"
echo "============================================================"
