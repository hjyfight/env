#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cmake -S "$PROJECT_DIR/gazebo" -B "$PROJECT_DIR/gazebo/build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$PROJECT_DIR/gazebo/build" -j 4
