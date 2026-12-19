#!/usr/bin/env bash
set -e
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
for scene in perimeter building_rooms; do
  bash run_demo.sh --scene "$scene" --no-server --duration "${1:-30}" --record --fast
done
