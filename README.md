# Go2 仿真验证平台 V0.5

基础版纯仿真验证环境：保留两套独立入口、各一个基础任务场景、一个行人目标和一个推车目标。

- 感知融合：http://127.0.0.1:8891
- 环境建模：http://127.0.0.1:8892

## 启动

```bash
cd /home/jyfight/virtual_env
bash start_environments.sh
```

单独启动：

```bash
bash environments/fusion/run.sh
bash environments/modeling/run.sh
```

## V0.5 保留内容

- 两套独立环境：多源异构感知融合、环境感知与建模。
- 每套环境一个基础任务场景：周界巡逻 / 多房间探测。
- MuJoCo + Go2 基础行走仿真。
- RGB、深度、模拟激光雷达基础数据。
- 1 个行人 + 1 个推车运动目标。
- 基础颜色检测、深度/雷达关联、基础目标跟踪。
- 基础占据地图、动态目标过滤和简单场景变化统计。
- 页面场景切换、暂停/继续、重置、视角切换、基础录制。
- 页面、视频画面和录制输出不显示时间、时长、实时倍率、频率等时间信息。

## V0.5 不包含内容

- 实机只读联动、DDS 接收、实机检测与实机录制。
- ROS 2 消息输出。
- 传感器参数与证据页、实机投影诊断、标定证据。
- Gazebo 物理仿真与 C++ 插件。
- 间距保护、完整巡逻验收和 V1.0 交付资料包。

## 验证

```bash
MUJOCO_GL=egl .venv/bin/python -m pytest -q
.venv/bin/python scripts/check_web.py
.venv/bin/python scripts/check_environments.py
```

## 目录

- `go2sim/`：基础仿真、感知、建图和网页后端。
- `environments/fusion/`、`environments/modeling/`：两套独立入口与配置。
- `web/index.html`：基础面板。
- `configs/`：传感器配置与基础场景配置。
- `assets/`：Go2 模型与行走策略资产。
- `docs/V0.5说明.md`：V0.5 基础说明。
