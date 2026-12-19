# Third-party sources

## Go2 physical/visual model

- Repository: https://github.com/google-deepmind/mujoco_menagerie
- Commit: `370c43965323c0944b433b202aac5058b5f907a9`
- Directory: `unitree_go2`
- Local files: `assets/unitree_go2/`
- License: BSD-3-Clause; see `assets/unitree_go2/LICENSE`.

The original XML and meshes are preserved. `go2sim/world.py` builds a derived scene in memory, sets joint damping/friction loss for the external PD controller, and adds simulated sensors and environmental geometry.

## Locomotion policy and observation/action contract

- Repository: https://github.com/fan-ziqi/rl_sar
- Commit: `376d42c9b128f963ab08579762d5a216a976ce39`
- Files: `policy/go2/base.yaml`, `policy/go2/robot_lab/config.yaml`, `policy/go2/robot_lab/policy.pt`.
- Local files: `assets/rl_sar/`.
- License: Apache-2.0; see `assets/rl_sar/LICENSE` and copyright notices in configuration files.

`go2sim/locomotion.py` implements the observation convention documented by this policy, including joint ordering, scaling and torque limits. It is a simulation-only adapter, not a physical Go2 controller.

## Runtime libraries

MuJoCo: https://github.com/google-deepmind/mujoco (Apache-2.0)

PyTorch, NumPy, SciPy, OpenCV, PyYAML, PyOpenGL and pytest are installed using their package distributions and retain their respective licenses. Package versions are recorded in `requirements.txt`; the CPU-only PyTorch version is pinned in `scripts/setup.sh`.

Original scene props and the browser dashboard are implemented directly in this project; no external people/warehouse image assets or hosted frontend libraries are used.
