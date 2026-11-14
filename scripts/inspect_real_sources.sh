#!/usr/bin/env bash
set -e
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
source /opt/ros/humble/setup.bash
for overlay in /home/jyfight/ros2_ws/install/setup.bash /home/jyfight/unitree_ros2/cyclonedds_ws/install/setup.bash; do
  if [ -f "$overlay" ]; then source "$overlay"; fi
done
source /home/jyfight/go2env.sh
if [ -n "${GO2_DDS_CONFIG:-}" ]; then
  test -f "$GO2_DDS_CONFIG" || { echo "DDS 配置不存在：$GO2_DDS_CONFIG"; exit 1; }
  export CYCLONEDDS_URI="file://$(realpath "$GO2_DDS_CONFIG")"
fi
export ROS_LOG_DIR="$PROJECT_DIR/outputs/real_sensor_checks/ros_logs"
# Archive new measurements without replacing the evidence used by existing reports.
PROBE_OUTPUT="outputs/real_sensor_checks/source_probe_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S).json"
exec .venv/bin/python scripts/inspect_real_sources.py --output "$PROBE_OUTPUT" "$@"
