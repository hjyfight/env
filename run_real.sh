#!/usr/bin/env bash
set -e
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"
source /opt/ros/humble/setup.bash
for overlay in /home/jyfight/ros2_ws/install/setup.bash /home/jyfight/unitree_ros2/cyclonedds_ws/install/setup.bash; do
  if [ -f "$overlay" ]; then source "$overlay"; fi
done
if [ -f /home/jyfight/go2env.sh ]; then source /home/jyfight/go2env.sh; fi
if [ -n "${GO2_DDS_CONFIG:-}" ]; then
  test -f "$GO2_DDS_CONFIG" || { echo "DDS 配置不存在：$GO2_DDS_CONFIG"; exit 1; }
  export CYCLONEDDS_URI="file://$(realpath "$GO2_DDS_CONFIG")"
fi
export ROS_LOG_DIR="$PROJECT_DIR/outputs/real/ros_logs"
export ROS_LOCALHOST_ONLY=0
export ROS_DOMAIN_ID=0
export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_cyclonedds_cpp}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1
exec .venv/bin/python -m go2sim.app --source real "$@"
