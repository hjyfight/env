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
if [[ " $* " == *" --ros "* ]]; then
  if [ -f /opt/ros/humble/setup.bash ]; then
    source /opt/ros/humble/setup.bash
  else
    echo '未找到 ROS 2 Humble：普通演示请去掉 --ros。'
    exit 1
  fi
  export ROS_LOCALHOST_ONLY=1
  export ROS_DOMAIN_ID=42
  export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
  export ROS_LOG_DIR="$PROJECT_DIR/outputs/ros_logs"
  unset CYCLONEDDS_URI FASTRTPS_DEFAULT_PROFILES_FILE FASTDDS_DEFAULT_PROFILES_FILE
fi
GO2SIM_APP_ENTRY=go2sim.app
if [[ " $* " == *" --environment fusion "* ]]; then
  GO2SIM_APP_ENTRY=go2sim.fusion_env.app
elif [[ " $* " == *" --environment modeling "* ]]; then
  GO2SIM_APP_ENTRY=go2sim.modeling_env.app
fi
exec .venv/bin/python -m "$GO2SIM_APP_ENTRY" "$@"
