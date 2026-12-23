# Go2 / Gazebo 两套仿真验证环境

源码仓库：https://github.com/hjyfight/env 。首次部署请按下文安装依赖并编译插件；当前目录路径请替换为本机克隆位置。仓库包含模型、配置、Word 交付文档和选定验证资料，详细范围见 [验证资料说明](outputs/README.md)。

当前默认使用 **Gazebo Fortress + Go2**，提供感知融合和环境建模两个独立页面，均支持 **周界巡逻、楼宇走廊、多房间探测**。Gazebo 计算真实的仿真接触动力学、RGB-D 和 GPU 雷达，Python 负责行走控制、融合、建图和网页展示。

已完成六组新参数 Gazebo 录制、47 项回归测试与 13 类 ROS 2 消息检查。RGB 424×240、原始深度 640×480、各自内参、内部 TF 和 6/10 Hz 频率已接入实机记录；相机与雷达相对安装按用户确认值接入。机身安装位姿、标定精度、深度物理误差和 MID360 扫描仍待核验。**当前不是已经验收的真实实验室数字孪生。**

```bash
cd /home/jyfight/virtual_env
bash start_environments.sh
```

- 感知融合：http://127.0.0.1:8891
- 环境建模：http://127.0.0.1:8892

[当前搭建报告](docs/虚拟仿真环境搭建报告.md) · [六组视频及验证证据](docs/两套环境三场景验证.md) · [Gazebo 传感器配置](configs/sensors_gazebo.yaml)。仿真无需实机在线。

交付文档初稿：[环境构建报告](docs/交付文件/环境构建报告.md) · [环境使用说明](docs/交付文件/环境使用说明.md) · [模型配置与测试资料索引](docs/交付文件/模型配置与测试资料索引.md)。

可编辑 Word：[构建报告](docs/交付文件/环境构建报告.docx) · [使用说明](docs/交付文件/环境使用说明.docx) · [资料索引](docs/交付文件/模型配置与测试资料索引.docx) · [三份文档打包下载](docs/交付文件/Go2_交付文档_Word版.zip)。

四个页面工具栏均有“传感器参数与记录”入口，例如 http://127.0.0.1:8891/sensors 。可查看内参、安装关系、实时运行配置与实机投影图，并下载原始记录。详见 [传感器对齐记录](docs/传感器参数对齐记录_20261114.md)。

三张地图已分开 Go2、行人与推车的活动路线，并在启动时检查整个活动范围的间距。运行时每个物理步检查实际仿真位姿，保守包围范围之间的间距低于 0.20 m 时停止仿真；网页“本次演示”显示保护状态和本次 Go2 / 目标最小间距。三张地图均已完成至少一圈巡逻验证，47 项测试通过，详见 [仿真间距保护验证](docs/仿真间距保护验证_20261114.md)。该保护用于仿真场景，尚未实现传感器驱动的自主避障。

## 实机数据展示与状态联动

Go2 上保持你已启动的 RealSense 和 Livox 驱动运行，在工作站执行：

```bash
cd /home/jyfight/virtual_env
bash start_real_environments.sh
```

| 实机入口 | 地址 | 当前功能 |
| --- | --- | --- |
| 传感器与感知 | http://127.0.0.1:8991 | 实际 RGB、深度、MID360 点云、YOLOv8 人体检测与深度定位、融合条件显示 |
| 环境与状态同步 | http://127.0.0.1:8992 | 实际位姿及 12 关节驱动 Go2 展示模型，原装雷达世界点云的短时体素累积 |

两套实机面板共用一个只读 DDS 接收器，分别维护估计状态、网页端口和录制目录。页面上的清空与录制互不影响。这样避免重复接收大体积消息和同时启动多个 DDS 接收器时的发现问题。单独运行也可使用 `bash run_real.sh --environment fusion` 或 `bash run_real.sh --environment modeling`；同时展示两个入口时使用上面的一键脚本。

该脚本使用本机已有 `/home/jyfight/go2env.sh` 与 Cyclone DDS 配置，在域 0 接收实机数据；不会启动或调整机器人驱动，没有运动命令发布器。仿真入口仍在 8891/8892，数据与实机分开保存。按 `Ctrl+C` 结束本次实机页面。

当前已测得 RGB/原始深度约 6 Hz、MID360 约 10 Hz、里程计约 150 Hz。原始深度为 640×480，RGB 为 424×240；工作站依据实际 CameraInfo 与 D435i 内部 TF，将深度对齐到彩色画面。

**实机数据展示和状态同步已完成；精确跨传感器融合与世界目标跟踪仍待标定。** 用户已确认 [`configs/real_go2.yaml`](configs/real_go2.yaml) 中 `livox_frame → camera_link` 为 `[0, -0.12, -0.03]` m、yaw `-1.5708` rad，camera_link 采用 X前/Y左/Z上；已接入，投影精度仍待标定。MID360 与原装里程计存在时间基准偏移，当前约 536 秒，不按到达时间强行拼接。真实检测器已从 HOG 更换为本地 YOLOv8n-seg，支持遮挡人体检测及实例掩码深度定位，目前只启用 person 类别，尚不识别推车。

实机页面显示“检测到的行人”、置信度和相机坐标位置，检测框不依赖雷达外参。更新服务后需要刷新浏览器页面才能载入新的界面。运行时使用本项目内的 TorchScript 模型及已安装的 Torch，不依赖另一工程的 Python 环境，也不自动下载模型。

录制保存在 `outputs/real/fusion/` 或 `outputs/real/modeling/`，含 MP4、逐帧状态和 1 Hz 数据快照。详细操作、坐标约定及验证结果见 [`docs/实机只读联动.md`](docs/实机只读联动.md)。

需要后台运行时使用 `bash start_real_environments.sh --background`；日志在 `outputs/real/runtime.log`，停止用 `bash stop_real_environments.sh`。后台模式也会先检查端口，避免重复启动。

## 直接运行

当前目录的依赖和模型已安装：

```bash
cd /home/jyfight/virtual_env
bash start_environments.sh
```

用这台电脑的浏览器分别打开：

| 验证环境 | 地址 | 独立启动 | 结果目录 |
| --- | --- | --- | --- |
| 多源异构感知融合 | http://127.0.0.1:8891 | `bash environments/fusion/run.sh` | `outputs/fusion/` |
| 环境感知与建模 | http://127.0.0.1:8892 | `bash environments/modeling/run.sh` | `outputs/modeling/` |

终端按 `Ctrl+C` 结束本次启动的进程。若提示端口已占用，先查看对应页面是否已运行。独立脚本可以用 `--port` 自定义端口。

两套专用页面分别位于 `web/fusion.html` 和 `web/modeling.html`，共享 Go2 底座，验证能力独立：

- **8891 感知融合**：原始 RGB、深度与雷达投影、三维统一点云、单模态 / 融合定位对比、D435i + MID360 参数摘要；支持四种感知模式和暗光、深度缺失、雷达稀疏注入。
- **8892 环境建模**：分层占据地图、覆盖路线、动态滤除对照、结构清单、动态台账、障碍变位及红绿时序变化高亮。
- 三类场景采用不同几何；两套环境的工况与路线也分别配置在 `configs/scenes/fusion/` 和 `configs/scenes/modeling/`，共六份专属配置。建模侧在 25 / 55 秒执行障碍移位与返回，也可手动触发。
- 点击录制后保存 `fusion_evaluation.json` 或 `modeling_evaluation.json`。两个环境可独立切换场景、暂停和重置。

具体工况、源码架构、评测口径和验证命令见 [独立工作台与六场景实现说明](docs/独立工作台与六场景实现说明.md)。

## 两个独立演示入口

```bash
bash scripts/run_fusion.sh --scene perimeter
bash scripts/run_mapping.sh --scene building_rooms
```

上述兼容脚本分别转到两个独立环境，默认端口不同，可同时运行。融合环境主画面展示多模态关联，不更新占据地图；建模环境以地图为主画面，可分别查看静态占据层、动态轨迹层和时序变化。两个环境的模块在后端固定，页面和 API 都不能把当前环境切换成另一套。

原 `bash run_demo.sh`（8872 端口）保留为共用开发总览，可切换模块。它不作为“两套环境”的独立交付入口。无需建立两份 Python 虚拟环境或复制 Go2 网格。

批量验证并录制“两套环境 × 三个场景”：

```bash
.venv/bin/python scripts/validate_environments.py --duration 20
```

该命令生成六份录像、各自报告与 `outputs/gazebo_validation.json`；已有本次运行的报告链接见上方验证证据。

开发总览也可以批量生成三套场景录像（参数为每套仿真秒数）：

```bash
bash scripts/record_all.sh 30
```

也可以单独录制：

```bash
bash run_demo.sh --scene hall --no-server --duration 30 --record --fast
```

`--fast` 取消实时限速；视频按仿真时间保存。没有 GPU 时自动使用 Mesa 软件渲染，运行会慢于实时，但录像的仿真时长不变。

下面保留的安装与 MuJoCo 底座说明属于旧实现参考；当前运行、参数和验收状态以以上 Gazebo 搭建报告为准。

## 已完成的功能与适用范围

| 部分 | 当前实现 |
| --- | --- |
| Go2 运动 | 12 关节动力学、地面接触、RL 策略输出关节目标、PD 力矩控制；机身位姿由物理仿真产生 |
| 任务路线 | 固定四点巡检路线，速度约 0.45 m/s；支持持续循环 |
| 三套场景 | 走廊房间、仓储货架、大厅座椅与绿植，使用简化几何素材 |
| 运动目标 | 3 个简化行人、2 个推车，沿固定闭合轨迹移动 |
| 图像与深度 | MuJoCo 渲染的 RGB 和理想对齐深度，加入轻微深度噪声 |
| 雷达 | 对场景几何进行射线求交，生成带遮挡的无标签 XYZ 点云 |
| 感知融合 | RGB 颜色特征分类 → 雷达投影到图像掩码 → 深度一致性过滤 → 按近似方差加权融合位置 |
| 跟踪 | 卡尔曼滤波、同类目标的匈牙利匹配、短时遮挡预测与超时删除 |
| 环境建模 | 激光射线更新占据概率，过滤已跟踪动态目标、清除空闲空间、衰减旧观测，并显示动态轨迹 |
| 保存 | MP4、JSONL 轨迹与状态、地图、RGB/深度/点云快照、运行指标 |

这是可以运行和扩展的**第一版演示工程**。颜色检测只适用于本项目的蓝色行人与橙色推车，不代表通用行人识别能力；位置为可见表面点的融合估计，和物体中心存在偏差。地图使用仿真位姿进行累积，尚未实现视觉/激光 SLAM、回环和自主避障。动态目标按运动学轨迹运动，不进行行人运动动力学仿真。

## 与实机配置对应

你提供的 Go2 机载电脑是 Ubuntu 20.04 / ARM64 / ROS 2 Foxy，使用 RealSense D435i；当前仿真工作站是 Ubuntu 22.04 / x86_64 / ROS 2 Humble。两者不需要安装成相同系统。

参数位于 [`configs/sensors.yaml`](configs/sensors.yaml)：

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| RGB/对齐深度分辨率 | 640 × 360 | 参考本机已有 RealSense 配置，可修改 |
| 相机垂直视场 | 43° | 理想针孔近似；内参由分辨率和视场计算 |
| 相机位置，基座坐标 | [0.32, 0, 0.10] m | 待实机测量，不能当作已标定外参 |
| 雷达位置，基座坐标 | [0.05, 0, 0.20] m | 待实机测量 |
| 雷达水平视场 | 360°，360 个方向 | 通用三维雷达近似 |
| 雷达垂直视场 | −7° 到 52°，24 个方向 | 可修改；并非 Livox 非重复扫描的精确复现 |
| 相机、雷达更新 | 同一仿真时间，10 Hz | 无真实传输延迟 |

实机雷达已确认是 Livox MID360，真实话题 `/livox/lidar` 已接收并验证为 PointCloud2。仿真仍使用通用射线扫描近似，没有精确复现 MID360 非重复扫描。相机与雷达的安装位置、姿态仍需标定；真实相机内参已从 CameraInfo 读取。仿真尚未建模 D435i 的 IMU、双目红外、畸变、深度孔洞及滚动快门等特性。

## ROS 2 输出

独立网页不依赖 ROS，需发布消息时：

```bash
bash run_demo.sh --ros
```

开发总览使用 `ROS_DOMAIN_ID=42`；独立融合环境使用域 **43**，建模环境使用域 **44**，避免同时运行时消息、时钟和 TF 混在一起。全部限定 `ROS_LOCALHOST_ONLY=1`，使用本机 Fast DDS，没有 Unitree SDK 或电机命令发布器。独立环境也可在各自脚本后加 `--ros`。

例如查看融合环境时，先运行 `bash environments/fusion/run.sh --ros`，然后在另一个终端执行：

```bash
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID=43 ROS_LOCALHOST_ONLY=1
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
unset CYCLONEDDS_URI FASTRTPS_DEFAULT_PROFILES_FILE FASTDDS_DEFAULT_PROFILES_FILE
ros2 topic list
rviz2 -d /home/jyfight/virtual_env/configs/demo.rviz
```

| 话题 | 消息类型 / 用途 |
| --- | --- |
| `/camera/color/image_raw` | `sensor_msgs/Image`，rgb8 |
| `/camera/color/camera_info` | `sensor_msgs/CameraInfo` |
| `/camera/aligned_depth_to_color/image_raw` | `sensor_msgs/Image`，32FC1，单位米，0 为无效 |
| `/camera/aligned_depth_to_color/camera_info` | 对齐深度内参 |
| `/livox/lidar` | `sensor_msgs/PointCloud2`，雷达坐标系 XYZ |
| `/odom`、`/go2/pose` | `nav_msgs/Odometry`、`geometry_msgs/PoseStamped`，仿真位姿 |
| `/joint_states` | `sensor_msgs/JointState` |
| `/sim/tracks` | `std_msgs/String`，JSON 跟踪结果 |
| `/sim/track_markers` | `visualization_msgs/MarkerArray` |
| `/map` | `nav_msgs/OccupancyGrid`，融合模式不发布 |
| `/clock`、`/tf`、`/tf_static` | 仿真时钟和坐标变换 |

坐标链为 `map → odom → base_link → camera_link → camera_color_optical_frame`，以及 `base_link → livox_frame`。位姿与点云单位米，基座 x 前、y 左、z 上；相机光学坐标 x 右、y 下、z 前。当前没有发布 RobotModel URDF；RViz 用点云、地图和目标标记查看，Go2 外形在网页的 MuJoCo 画面中查看。

本机 Humble 已通过现有 Cyclone DDS 配置接收机载 Foxy 的标准传感器消息和 Unitree 状态消息。该结果针对当前两台机器及网络配置，不代表任意 DDS/发行版组合都已验证。域 0 的实机接收入口使用 `run_real.sh`，上面的 `--ros` 仍只用于本机仿真输出。

## 文件与验证

- `go2sim/`：物理仿真、传感器、融合、跟踪、建图、网页后端和 ROS 桥接。
- `environments/fusion/`、`environments/modeling/`：两套独立入口、环境配置和使用说明。
- `web/index.html`：不依赖 CDN 的中文面板。
- `assets/`：固定提交版本的开源 Go2 网格、模型和行走策略；保留上游许可证。
- `outputs/fusion/`、`outputs/modeling/`：两套环境分别保存的录像、结果和运行报告。原 `demo_corridor/` 等目录保留初版总览录像。
- `docs/验收记录.md`：本机运行与验证结果。
- `docs/项目说明.md`：平台组成、处理流程、虚实对应与后续扩展。

```bash
.venv/bin/python -m pytest -q
bash scripts/check_ros.sh
.venv/bin/python scripts/check_web.py
.venv/bin/python scripts/check_walk.py
.venv/bin/python scripts/check_recordings.py
.venv/bin/python scripts/check_environments.py
```

在新电脑上安装依赖（需要 Python 3.10 或兼容版本、可用 EGL/Mesa/NVIDIA 图形环境和网络）：

```bash
bash scripts/setup.sh
```

项目依赖安装在 `.venv` 中。模型下载脚本固定上游提交并校验 Git blob SHA-1。完整来源见 [`THIRD_PARTY.md`](THIRD_PARTY.md)。本机 RTX 3090 驱动已确认正常；若在受限执行环境中 `nvidia-smi` 失败，不能据此判断宿主驱动损坏。
