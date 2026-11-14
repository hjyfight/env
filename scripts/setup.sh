#!/usr/bin/env bash
set -e
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
if [ ! -x .venv/bin/python ]; then
  if ! python3 -m venv --system-site-packages .venv; then
    curl -fsSL --retry 3 https://bootstrap.pypa.io/virtualenv.pyz -o /tmp/go2_virtualenv.pyz
    python3 /tmp/go2_virtualenv.pyz --no-periodic-update --app-data /tmp/go2-virtualenv-cache --system-site-packages .venv
  fi
fi
.venv/bin/python -m pip install --cache-dir /tmp/go2-pip-cache -r requirements.txt
.venv/bin/python -m pip install --cache-dir /tmp/go2-pip-cache 'torch==2.6.0+cpu' --index-url https://download.pytorch.org/whl/cpu
python3 scripts/fetch_assets.py
echo '环境就绪。启动：bash run_demo.sh'
