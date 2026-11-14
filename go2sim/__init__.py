"""Go2 pure simulation, perception fusion and dynamic mapping demo."""
import os
from pathlib import Path

# Offscreen EGL also works through Mesa on machines without an accessible GPU.
os.environ.setdefault('MUJOCO_GL', 'egl')
if not Path('/dev/nvidia0').exists() and Path('/usr/share/glvnd/egl_vendor.d/50_mesa.json').exists():
    os.environ.setdefault('__EGL_VENDOR_LIBRARY_FILENAMES', '/usr/share/glvnd/egl_vendor.d/50_mesa.json')
