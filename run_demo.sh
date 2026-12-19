#!/usr/bin/env bash
set -e
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"
if [ ! -x .venv/bin/python ]; then
  echo '尚未安装依赖，请先运行 bash scripts/setup.sh'
  exit 1
fi
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MUJOCO_GL="${MUJOCO_GL:-egl}"
exec .venv/bin/python -m go2sim.app "$@"
