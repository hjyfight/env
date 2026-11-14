#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ ! -f "$PROJECT_DIR/gazebo/build/libgo2_twin.so" || "$PROJECT_DIR/gazebo/TwinSystem.cc" -nt "$PROJECT_DIR/gazebo/build/libgo2_twin.so" || "$PROJECT_DIR/gazebo/CMakeLists.txt" -nt "$PROJECT_DIR/gazebo/build/libgo2_twin.so" ]]; then
  bash "$PROJECT_DIR/scripts/build_gazebo.sh"
fi
exec bash "$PROJECT_DIR/run_demo.sh" --engine gazebo "$@"
