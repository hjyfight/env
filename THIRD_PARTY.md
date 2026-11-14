# Third-party sources

## Go2 physical/visual model

- Repository: https://github.com/google-deepmind/mujoco_menagerie
- Commit: `370c43965323c0944b433b202aac5058b5f907a9`
- Directory: `unitree_go2`
- Local files: `assets/unitree_go2/`
- License: BSD-3-Clause; see `assets/unitree_go2/LICENSE`.

The original XML and meshes are preserved. `go2sim/world.py` builds a derived scene in memory, sets joint damping/friction loss for the external PD controller, and adds simulated sensors and environmental geometry. Sensor casing mass is not added to the policy's robot model.

## Locomotion policy and observation/action contract

- Repository: https://github.com/fan-ziqi/rl_sar
- Commit: `376d42c9b128f963ab08579762d5a216a976ce39`
- Files: `policy/go2/base.yaml`, `policy/go2/robot_lab/config.yaml`, `policy/go2/robot_lab/policy.pt`.
- Local files: `assets/rl_sar/`.
- License: Apache-2.0; see `assets/rl_sar/LICENSE` and copyright notices in configuration files.

`go2sim/locomotion.py` implements the observation convention documented by this policy and `src/rl_sar/library/core/rl_sdk/rl_sdk.cpp`, including FR/FL/RR/RL joint ordering, scaling and torque limits. It is a simulation-only adapter, not a physical Go2 controller. Model loading uses the pinned and blob-verified TorchScript artifact.

## Real person segmentation model

- Model: Ultralytics YOLOv8n-seg, COCO-trained instance segmentation; only class 0 (person) is enabled.
- Source release: https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n-seg.pt
- Reused the existing local checkpoint from `/home/jyfight/Project/rtabmap_slam/models/yolov8n-seg.pt`.
- Local checkpoint and TorchScript artifact: `assets/perception/`.
- License: AGPL-3.0; retained in `assets/perception/LICENSE`.
- Checkpoint SHA-256: `a7cd8f929e1903d78a12a48efecab430209f18dc46cb96c3599a5980c63c423c`.
- Export: Ultralytics 8.3.40 / Torch 2.5.1+cpu, fixed 640×640 TorchScript. Artifact SHA-256 and export metadata are in `assets/perception/manifest.json`.
- Deployment uses Torch 2.6 CPU, without importing Ultralytics or using the source project's virtual environment.

## Runtime libraries

MuJoCo: https://github.com/google-deepmind/mujoco (Apache-2.0)

PyTorch, NumPy, SciPy, OpenCV, PyYAML, PyOpenGL and pytest are installed using their package distributions and retain their respective licenses. Package versions are recorded in `requirements.txt`; the CPU-only PyTorch version is pinned in `scripts/setup.sh`.

Original scene props and the browser dashboard are implemented directly in this project; no external people/warehouse image assets or hosted frontend libraries are used.
