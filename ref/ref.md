Go2 多源感知融合与环境建模仿真平台使用手册

本文档参考 使用手册.doc 的章节体例与图文编排方式，结合 virtual_env 项目的最新代码、脚本及前端界面（index.html、sensors.html、real.html）整理编写。正文中所有 【截图 X】 标记均标明了该处应截取的画面内容与重点标注，文末附录提供完整截图清单以便统一补图成册。

第一章 平台环境介绍

Go2 多源感知融合与环境建模仿真平台是一套面向四足机器人（Unitree Go2）感知算法验证、动态环境建图与虚实参数对照的本地化验证系统。平台默认以 Gazebo Fortress 6 作为物理动力学与传感器仿真底座（同时保留旧版 MuJoCo 兼容后端），由 C++ 系统插件（TwinSystem.cc）负责物理状态同步与传感器原始流采集，Python 后端负责 50 Hz RL 行走策略推理、200 Hz PD 力矩控制、RGB-D/LiDAR 多源融合、卡尔曼目标跟踪、2D 动态滤除占据建图、ROS 2 标准消息桥接及 Web 可视化服务。

本平台采用“共用底座、两套独立功能入口”的架构设计：

多源异构感知融合验证环境（端口 8891）：聚焦可见光（RGB）、原始深度对齐与激光雷达（LiDAR）的统一坐标表达、跨模态关联融合及多目标跟踪验证。
环境感知与建模验证环境（端口 8892）：聚焦动态目标过滤后的静态占据栅格建图、动态轨迹维护以及场景占据/目标时序变化监测。
实机只读联动环境（端口 8991 / 8992，可选）：在不向真实 Go2 发送任何运动控制指令的前提下，共用单路 DDS 只读接收器订阅实机 RealSense D435i、Livox MID360、里程计与 12 关节状态，进行本地 YOLOv8n-seg 行人检测、实时点云/体素显示及数据录制。

平台适用于机器人感知融合测试、动态环境建模演示、传感器虚实参数核验以及项目交付验收。在未连接真实 Go2 机器人时，工作站可完全离线独立完成三类典型任务场景（周界巡逻、楼宇走廊、多房间探测）的仿真演示与数据录制。

【截图 1】平台整体运行效果总览图

截取内容：浏览器中同时打开（左右分屏或主画面展示）http://127.0.0.1:8891（多源异构感知融合）与 http://127.0.0.1:8892（环境感知与建模）正常运行时的完整页面。
画面要点：右上角状态显示 仿真运行中，场景画面、融合框、占据地图和点云均有实时内容。
1.1 环境安装与配置

本平台面向 Ubuntu 22.04 LTS（x86_64） 工作站环境开发与验证。如使用已部署好的工作站，可直接跳至 1.2 启动方式；若需在新主机首次部署，请按以下步骤执行。

1.1.1 软硬件前置条件
类别	要求说明
操作系统	Ubuntu 22.04 LTS（x86_64）
显卡与渲染	推荐配备独立 GPU（如 NVIDIA RTX 3090）及可用 EGL 驱动；无 GPU 时可回退 Mesa 软件渲染（实时倍率会显著降低）
基础工具	Python 3.10+（含 python3-venv）、curl、cmake（≥ 3.16）、g++（支持 C++17）
系统软件源	需已提前配置好 ROS 2 Humble 与 Gazebo Fortress 的 apt 软件源（项目脚本不自动添加软件源）
项目源码与资产	准备项目根目录 /home/jyfight/virtual_env；跨主机迁移时切勿直接拷贝 .venv，应在新主机重建
1.1.2 第一步：创建 Python 虚拟环境并安装依赖与模型资产

进入项目根目录，运行一键环境初始化脚本 scripts/setup.sh：

bash
cd /home/jyfight/virtual_env
bash scripts/setup.sh

该脚本会自动完成以下工作：

创建包含系统站点的虚拟环境 .venv（python3 -m venv --system-site-packages .venv，失败时自动回退至 virtualenv.pyz）。
按 requirements.txt 安装核心 Python 依赖：mujoco==3.3.7、numpy==1.26.4、PyOpenGL==3.1.10、PyYAML==6.0.2、scipy==1.14.1、opencv-python-headless==4.10.0.84、pytest==8.3.5、setuptools==79.0.1。
从 PyTorch CPU 源安装固定版本 torch==2.6.0+cpu。
调用 scripts/fetch_assets.py 对照 assets/manifest.json 校验 Go2 模型与 rl_sar 行走策略资产的 Git Blob SHA-1；已完整存在的资产自动跳过下载，缺失资产自动拉取并校验。

执行结束终端输出 环境就绪。启动：bash run_demo.sh 即表示 Python 环境与仿真模型资产就绪。

【截图 2】Python 虚拟环境安装与资产校验完成终端图

截取内容：终端执行 bash scripts/setup.sh 结束时的界面。
画面要点：清晰可见虚拟环境安装成功及末尾 环境就绪。启动：bash run_demo.sh 提示。
1.1.3 第二步：安装 Gazebo Fortress 与 ROS 2 桥接开发包

运行 scripts/install_gazebo.sh（需 sudo 权限）：

bash
bash scripts/install_gazebo.sh

实际执行的安装命令为：

bash
sudo apt-get install --no-install-recommends ignition-fortress libignition-gazebo6-dev ros-humble-ros-gz

【截图 3】Gazebo Fortress 系统包安装完成终端图

截取内容：终端执行 bash scripts/install_gazebo.sh 完成（或执行 ign gazebo --version 显示 6.18.0 等版本信息）的界面。
1.1.4 第三步：编译 Gazebo C++ 孪生插件

运行 scripts/build_gazebo.sh，编译 gazebo/TwinSystem.cc：

bash
bash scripts/build_gazebo.sh

脚本调用 CMake（Release 模式，4 线程编译）依赖 ignition-gazebo6、ignition-transport11、ignition-msgs8，构建成功后会在 gazebo/build/ 下生成 libgo2_twin.so。

【截图 4】Gazebo 插件 CMake 编译成功终端图

截取内容：终端执行 bash scripts/build_gazebo.sh 的构建输出及 ls -lh gazebo/build/libgo2_twin.so 结果。
画面要点：显示 [100%] Built target go2_twin 且 libgo2_twin.so 文件已生成。
1.1.5 第四步：安装结果自检（回归测试）

部署完成后，运行项目单元测试以验证物理导出、传感器对齐、感知融合、建图与间距保护链路是否全部正常：

bash
.venv/bin/python --version
MUJOCO_GL=egl .venv/bin/python -m pytest -q

当全部用例显示 passed（无 failed）时，说明工作站仿真环境已安装配置完毕。

【截图 5】pytest 回归测试全部通过终端图

截取内容：终端执行 MUJOCO_GL=egl .venv/bin/python -m pytest -q 的输出结果。
画面要点：可见全部测试用例数量及绿色 passed 汇总行。
1.2 启动方式

平台采用“本地 Python 服务 + 内置 Web 控制台”一体化运行模式，无需单独启动前端编译服务器。

1.2.1 一键启动两套仿真环境（推荐）

打开终端，进入项目根目录执行 start_environments.sh：

bash
cd /home/jyfight/virtual_env
bash start_environments.sh

脚本会先检查 8891、8892 端口是否空闲、按需自动重编 libgo2_twin.so，随后并发启动两套独立 Gazebo 仿真进程，并在终端打印访问地址：

text
环境一 http://127.0.0.1:8891  |  环境二 http://127.0.0.1:8892
Ctrl+C 停止本次启动的两个环境。
环境一（多源异构感知融合）：http://127.0.0.1:8891（默认场景：周界巡逻 perimeter）
环境二（环境感知与建模）：http://127.0.0.1:8892（默认场景：多房间探测 building_rooms）

【截图 6】一键启动双仿真环境终端图

截取内容：终端运行 bash start_environments.sh 后打印出 8891 与 8892 访问地址的画面。
画面要点：红框标出 http://127.0.0.1:8891 和 http://127.0.0.1:8892 地址提示。
1.2.2 单独启动某一环境（可选）

如需单独启动或指定自定义场景/端口，可分别运行对应入口脚本：

bash
# 仅启动感知融合环境（默认端口 8891）
bash environments/fusion/run.sh
# 仅启动环境建模环境（默认端口 8892）
bash environments/modeling/run.sh
# 指定场景与备用端口启动示例
bash environments/fusion/run.sh --scene building_corridor --port 8893
1.2.3 正常退出方式
若网页端正在录制数据，先点击页面工具栏的 ■ 停止录制，确认底部已显示录制保存路径。
切回启动终端，按下 Ctrl+C，等待 Gazebo 与 Python 进程安全退出。
注意：仅关闭浏览器标签页不会终止后台仿真进程；若再次启动提示端口占用，请先确认已有服务是否仍在运行。
1.3 主界面模块介绍

在工作站本机浏览器输入 http://127.0.0.1:8891（感知融合）或 http://127.0.0.1:8892（环境建模），即可进入对应的仿真操作工作台。两套界面采用统一的深色仪表盘布局（对应源码 web/index.html），区别在于建模环境会自动将 环境占据地图 卡片置顶显示。

【截图 7】仿真环境主界面全貌标注图（以 8891 感知融合页为例）

截取内容：浏览器最大化显示 http://127.0.0.1:8891 完整页面（包含顶部标题栏、工具栏、4 个指标卡及 6 个视图卡片）。
建议标注：在图上用方框和数字标出 4 大区域：① 顶部标题与运行状态徽章、② 操作工具栏、③ 实时运行指标栏、④ 多视图可视化与目标跟踪区。

主界面由以下四个核心区域组成：

1. 顶部标题与状态徽章

显示当前验证环境名称（如 具身智能多源异构感知融合 或 具身智能环境感知与建模）、功能副标题，右侧状态徽章实时反馈系统状态：

正在连接 / 正在加载：Gazebo 场景与行走策略初始化中。
仿真运行中：物理步进、传感器采样与融合/建图均正常推进。
已暂停：仿真时间冻结，等待继续。
运行异常：发生碰撞间距保护触发、跌倒或 Gazebo 进程中断，下方橙色提示条会给出详细报错与日志路径。
2. 操作工具栏

位于指标卡上方，提供 6 项核心交互控制：

场景下拉框：在 周界巡逻、楼宇走廊、多房间探测 三张任务地图间切换。
暂停 / 继续：暂停或恢复当前环境的 Gazebo 物理推进（不影响另一端口的环境）。
重置：重新初始化当前场景的机器人位置、动态目标及统计计数。
切换全景 / 机载视图：在第三人称场景俯瞰全景图与 Go2 机载前视画面间切换。
● 录制数据 / ■ 停止录制：启停当前会话的视频与结构化数据录制（录制中按钮变为橙红高亮）。
传感器参数与记录 ↗：跳转至 /sensors 传感器虚实参数对照与原始记录下载页。

【截图 8】顶部状态栏与操作工具栏局部放大图

截取内容：截取页面顶部标题栏、状态徽章及整行工具栏按钮的局部清晰图。
3. 实时运行指标栏

工具栏下方并排展示 4 张关键运行指标卡：

仿真时间：累计物理仿真秒数，下方注明物理引擎名称（Gazebo Fortress 6）与 实时倍率（低于 1.0 表示运行慢于真实时间）。
机器人行程：本次运行 Go2 累计行走距离（米），下方显示机身实时世界坐标 x / y / z m。
当前跟踪 / 融合观测：左侧为卡尔曼跟踪器当前确认的轨迹数量，右侧为本帧获得 RGB-D + LiDAR 联合支持的融合观测数；下方注明 场景运动目标 5 个。
雷达点数：本帧有效激光雷达点数量，下方显示 相机 6 Hz · 雷达 10 Hz 采样配置。

【截图 9】4 项实时运行指标卡局部图

截取内容：截取运行稳定后 4 个指标卡片都有有效数值的局部图（确保数值不为 —）。
4. 六宫格核心视图面板

主画面区以 2 列网格排布 6 个核心可视化面板：

Go2 场景与行走：展示当前任务场景的三维渲染画面与 Go2 四足步态行走过程，右上角标注场景名称。
相机与融合结果：展示 RGB 画面叠加的绿色激光雷达投影点，以及蓝/橙色检测框（标注类别 person/cart、跟踪编号 #ID 与关联雷达点数 L:N）。
环境占据地图：展示 2D 占据栅格图（深灰为未知区域、浅蓝灰为空闲区域、亮青灰为静态障碍物），右上角显示 已观测格数 与 分辨率 0.15 m，底部实时汇报 新增占据格、清空格 与 累计变化事件（在 8892 建模页自动排在第一位）。
激光点云与机器人轨迹：交互式 3D Canvas 视图，按高度着色绘制世界坐标点云与绿色机器人历史轨迹，黄色圆点标识 Go2 当前位置，支持鼠标左键拖动旋转、滚轮缩放。
相机深度：以 0–12 米 Turbo 伪彩色显示对齐后的米制深度图，深色代表超出量程或无效像素。
目标跟踪：表格实时列出每个已确认目标的 ID、类别（行人/推车）、位置 x/y（米） 与 速度（米/秒），卡片底部显示当前或最近一次的录制输出目录。
1.4 两大仿真核心模块与辅助模块概览
多源异构感知融合模块（8891）：核心处理链路在 perception.py 中实现，依次执行 RGB 目标检测 -> 对齐深度反投影 -> 雷达点经外参投影至掩码并做深度一致性筛选 -> 相机/雷达方差加权位置融合 -> 遮挡碎片合并 -> 匈牙利数据关联与卡尔曼滤波跟踪。该模块不更新静态占据地图，录制时额外生成 fusion_results.jsonl。
环境感知与建模模块（8892）：在感知跟踪基础上调用 mapping.py 与 modeling.py，将已跟踪动态目标半径内的雷达点剔除后更新静态对数几率占据地图（带时间指数衰减以消除残影），同时记录障碍格网增删与目标 appeared/moved/lost 时序事件，录制时额外生成 map.png、occupancy.npy、dynamic_tracks.jsonl、scene_changes.jsonl 和 scene_reference.json。
传感器参数与虚实对照模块（/sensors）：集中核查实机采集参数、Gazebo 当前加载参数、安装外参矩阵与原始证据下载。
实机只读联动模块（8991 / 8992）：独立于仿真的硬件数据接入入口，详见第四章。

【截图 10】环境感知与建模页（8892）主界面对比图

截取内容：打开 http://127.0.0.1:8892（默认多房间探测场景），展示 环境占据地图 卡片置顶且已建出明显墙体轮廓的页面画面。
第二章 环境与传感器配置管理介绍

本章对应平台的参数核验与配置管理功能，包括网页端 传感器参数与记录 管理页面，以及本地传感器 YAML、场景布局 JSON 和间距保护配置的调整方法。

2.1 传感器参数与虚实对照页（/sensors）

在任一仿真或实机页面顶部工具栏点击 传感器参数与记录 ↗（或直接访问 http://127.0.0.1:8891/sensors / 8892/sensors），即可进入传感器参数管理页面（源码 web/sensors.html）。

【截图 11】传感器参数与虚实对照页顶部总览图

截取内容：/sensors 页面上半部分，包含标题、实机采集时间、刷新记录 与 下载完整参数 JSON 按钮、3 个核验状态徽章、4 张传感器概览卡及当前入口运行状态提示条。

页面主要包含以下功能模块：

顶部操作与核验徽章

刷新记录：重新向 /api/sensors 拉取最新配置与运行核验状态。
下载完整参数 JSON：将完整参数清单保存为本地 sensor-records.json。
状态徽章：分别标示 内参与采样频率、相机 / 雷达相对安装、Go2 机身安装 的核验与确认状态（绿色表示已核验/一致，琥珀色表示待确认）。
4 张硬件参数卡：快速呈现 RealSense 彩色图像（424 × 240，6 Hz）、RealSense 原始深度（640 × 480，16UC1，6 Hz，对齐后 424 × 240）、Livox MID360（10 Hz）及相机相对雷达安装偏移（−12 cm / −3 cm，绕 Z 轴约 −90°）。
当前入口运行状态条：显示当前仿真入口是否已加载与本页一致的参数，以及实时统计的原生采样率（RGB / 深度 / 雷达实际 Hz）。

实机记录与仿真配置对照表 逐行对比设备型号、RGB 分辨率/内参/畸变、RGB 与深度频率、原始深度分辨率与内参、深度对齐方式、雷达频率/扫描方式/量程以及相机↔雷达与机身安装关系，并在最右侧标明 参数一致、驱动参数一致、几何关系已接入 或仿真近似说明。

【截图 12】实机记录与仿真配置对照表截图

截取内容：向下滚动 /sensors 页面，完整截取 实机记录与仿真配置 表格。

相机与雷达安装关系 & 相机内参/内部 TF

左侧展示 livox_frame → camera_link 的平移（[0, -0.12, -0.03] m）与旋转（RPY [0, 0, -1.5708] rad），点击 查看变换矩阵及机身安装参数 可展开完整 JSON 详情。
右侧展示 RGB 与原始深度的 
3
×
3
3×3 内参矩阵 
𝐾
K，点击 完整 K / D / R / P 与内部 TF 可展开全部畸变系数与实机 /tf_static 成像器变换参数。

实际雷达投影检查与原始记录下载

若已留存实机投影诊断证据，页面会展示按确认外参将真实 MID360 点投影到 RGB 图像的核验图及深度差中位数/P95 统计。
页面底部 原始记录与验证证据 提供多个 JSON 证据文件的一键下载链接。

【截图 13】安装关系展开详情、实际雷达投影检查与证据下载区截图

截取内容：展开 查看变换矩阵及机身安装参数 或 完整 K / D / R / P 与内部 TF 后，连同下方的 实际雷达投影检查 图和 原始记录与验证证据 下载区一起截取。
2.2 传感器与场景配置文件管理

如需自定义传感器参数、场景几何体、巡逻路线或动态目标路径，请按以下步骤修改配置文件（修改前请先停止对应仿真进程并备份原文件，修改后重启生效，仅刷新网页不会重载配置）：

配置需求	文件位置	关键字段与注意事项
相机分辨率、内参、频率与内部 TF	configs/sensors_gazebo.yaml 的 camera	需同时核对 RGB 与 raw_depth；Gazebo 启动后会回读 CameraInfo 强校验内参一致，不匹配会报错退出
激光雷达线数、视场、量程与频率	同文件的 lidar	horizontal_samples、vertical_samples、vertical_fov_deg、update_rate_hz
相机/雷达相对外参	同文件的 relative_camera_lidar	平移单位米，RPY 单位弧度，坐标系约定 camera_link（X 前、Y 左、Z 上）
仿真步长与行走速度	同文件的 simulation	timestep（默认 0.005 s）、robot_speed（默认 0.45 m/s）、lidar_association_tolerance_seconds（默认 0.055 s）
占据栅格分辨率	同文件的 mapping.resolution	默认 0.15 m；地图边界自动从场景 bounds_m 读取
建筑结构与固定障碍	configs/scenes/<场景>.json 的 geometries	位置单位米、box.size_m 为三轴半长、姿态 rpy_deg 为度
巡逻路线与动态目标	同文件的 robot_route_m、actors	每场景要求至少 5 个动态目标且同时包含 person 与 cart；修改路径必须满足同文件 separation 间距检查
实景场地资料来源	同文件的 provenance	示例场景为 status: "example"；接入实测场地时改为 "measured" 并填写 site 与 evidence 文件路径
使用独立配置副本做试验（避免破坏默认配置）
bash
# 使用自定义传感器配置副本启动
bash run_gazebo.sh --environment fusion --config configs/sensors_trial.yaml --port 8893
# 使用自定义实测场景目录启动
bash run_gazebo.sh --environment modeling --scene building_rooms --scene-dir /path/to/my_scenes --port 8894
间距保护机制说明

平台在 separation.py 中内置了双层安全守卫：

启动前静态包络校验：计算 Go2 巡逻路线与各动态目标活动包络的保守净间距，不满足 route_clearance_m 或 actor_clearance_m 时直接拒绝启动。
运行时逐物理步监控：每 5 ms 校验机器人与目标、目标与目标的实测净间距，一旦低于 stop_clearance_m 即触发 Simulation separation guard 并主动停机保留报错信息。

【截图 14】配置文件示例图（可选，用于技术交付版手册）

截取内容：编辑器中打开 configs/sensors_gazebo.yaml 或 configs/scenes/perimeter.json 的关键配置片段。
第三章 核心仿真操作流程（结合实例分步演示）

本章结合平台最常用的两个核心验证实例，分步演示从进入页面、场景运行、交互观察到数据录制与产物核验的完整操作流程。

3.1 实例一：多源异构感知融合验证全流程（周界巡逻场景）

本实例在 环境一（http://127.0.0.1:8891） 下完成周界巡逻场景的多源感知融合与目标跟踪演示。

第一步：进入感知融合验证环境
确认已通过 bash start_environments.sh（或 bash environments/fusion/run.sh）启动服务。
在浏览器地址栏输入 http://127.0.0.1:8891 回车进入页面。
等待约 5–10 秒，待右上角状态徽章由 正在加载 变为绿色 仿真运行中，且 仿真时间 开始持续递增、Go2 开始沿预设巡逻路线行走。

【截图 15】进入 8891 感知融合页面并成功运行画面

截取内容：http://127.0.0.1:8891 刚进入稳定运行状态时的整页截图。
画面要点：右上角显示 仿真运行中，场景下拉框为 周界巡逻，仿真时间与机器人行程开始增长。
第二步：核对任务场景与切换视角观察
确认工具栏 场景 下拉框已选中 周界巡逻（如需验证其他任务环境，可在此切换为 楼宇走廊 或 多房间探测，切换后仿真时间将从 0 重新初始化）。
在 Go2 场景与行走 卡片中观察 Go2 四足步态及场景内 3 个行人、2 个推车的持续运动。
点击工具栏 切换全景 / 机载视图 按钮，可将左上角画面切换为 Go2 机载第一人称视角；再次点击切回场景全景视角。

【截图 16】场景下拉切换菜单 / 切换机载视图对比图

截取内容：图 16a 截取点击 场景 下拉框展开三张地图选项的画面；图 16b 截取点击 切换全景 / 机载视图 后，Go2 场景与行走 卡片切换为机载视角的画面。
第三步：观察 RGB / 深度 / 雷达多源融合结果与目标跟踪
查看 相机与融合结果 卡片：
画面上的绿色小点为经过外参投影到 RGB 图像平面的激光雷达点云。
当行人（蓝色框）或推车（橙色框）进入视野时，检测框上方会显示 person #ID L:点数 或 cart #ID L:点数，直观表明雷达点与图像目标的关联情况。
对照查看 相机深度 卡片：确认目标在对齐后的米制深度图中轮廓清晰、距离色彩连续（0–12 米 Turbo 色带）。
查看右下角 目标跟踪 表格及顶部 当前跟踪 / 融合观测 指标卡：核对各跟踪目标的 ID、类别、位置 x/y（米） 和 速度（米/秒） 是否随目标移动持续更新。
说明：当目标离开视野或被遮挡时，当前跟踪数会少于场景运动目标总数（5 个）；重新进入视野后跟踪器可能分配新的 ID。

【截图 17】相机融合检测框、深度图与目标跟踪表联动截图

截取内容：选取画面中同时出现行人或推车且获得雷达点关联（L: 数值 > 0）的时刻，截取包含 相机与融合结果、相机深度 和 目标跟踪 表格的清晰区域。
画面要点：目标检测框清晰、绿色雷达投影点可见、目标跟踪表格内至少有 1–3 行实时位置与速度数据。
第四步：三维点云与机器人轨迹交互查看
将鼠标移至 激光点云与机器人轨迹 卡片的画布区域。
按住鼠标左键拖动可 360° 旋转并调整俯仰视角，滚动鼠标滚轮可放大/缩小点云视图。
观察黄色圆点（Go2 当前位置）、浅绿色折线（Go2 历史行走轨迹）及按高度着色的三维激光点云结构。

【截图 18】三维点云与机器人轨迹交互旋转后的视图

截取内容：手动旋转并适当放大 激光点云与机器人轨迹 画布后的卡片截图。
画面要点：可清晰分辨场景墙体/障碍物点云轮廓、绿色机器人轨迹及黄色机器人标记点。
第五步：暂停 / 继续与重置控制
如需定格某一帧画面做详细分析，点击工具栏 暂停，右上角状态变为 已暂停，按钮文字切换为 继续，仿真时间与图像停止刷新。
点击 继续 恢复仿真；若需从起点重新演示当前场景，点击 重置。

【截图 19】仿真暂停状态界面局部图（可选）

截取内容：点击 暂停 后右上角状态显示 已暂停、按钮显示 继续 的顶部工具栏局部图。
第六步：录制感知融合演示数据并核验产物
点击工具栏 ● 录制数据，按钮变为橙红高亮 ■ 停止录制，同时右下角 目标跟踪 卡片底部显示本次实时保存目录，格式为：
text
/home/jyfight/virtual_env/outputs/fusion/<时间戳>_perimeter
保持运行 15–30 秒（或按需完成整圈巡逻）后，点击 ■ 停止录制，按钮恢复为 ● 录制数据，底部保留最终保存路径。
在文件管理器或终端打开该录制目录，核对生成的交付文件（demo.mp4、preview.jpg、fusion_results.jsonl、telemetry.jsonl、sensors_latest.npz、sensor_comparison.json、summary.json、run_report.md、gazebo_world/ 等），并可使用视频播放器回看 1280×720 组合演示视频 demo.mp4。

【截图 20】录制进行中与停止录制后的保存目录提示截图

截取内容：图 20a 截取工具栏 ■ 停止录制 高亮状态及底部显示录制路径的画面；图 20b 截取终端 ls -la outputs/fusion/<时间戳>_perimeter 目录产物清单（或 demo.mp4 播放画面）。
3.2 实例二：环境感知与建模验证全流程（多房间探测场景）

本实例在 环境二（http://127.0.0.1:8892） 下演示动态目标滤除、静态 2D 占据栅格建图与时序变化监测。

第一步：进入环境建模页面并确认初始场景
在浏览器新标签页打开 http://127.0.0.1:8892，进入 具身智能环境感知与建模 界面。
默认加载 多房间探测（building_rooms）场景，且 环境占据地图 卡片自动置顶排在主视图首位。
第二步：观察静态占据地图逐步构建与动态残影滤除
随着 Go2 沿多房间巡逻路线行进并进出南北两侧房间，观察 环境占据地图 中已观测区域逐步扩大，房间隔墙、门洞和固定柜体形成清晰的亮色占据边界。
观察卡片右上角 已观测 X 格 · 分辨率 0.15 m 数值持续增长，同时底部状态栏实时显示：
text
新增占据 X 格 · 清空 Y 格 · 累计变化事件 Z
当动态行人或推车经过传感器视野时，由于建模模块结合感知跟踪结果屏蔽了动态目标附近的点并施加时间指数衰减，动态目标不会在静态地图层留下永久“鬼影”。

【截图 21】多房间探测场景环境占据地图动态构建过程截图

截取内容：运行 30 秒以上后，截取 http://127.0.0.1:8892 的 环境占据地图 与 Go2 场景与行走 卡片。
画面要点：地图已清晰建出房间隔断与门洞轮廓，右上角可见数千个已观测地图格，底部可见非零的 累计变化事件。
第三步：验证双环境完全独立互不干扰
在 8892（建模页）点击 暂停 或切换场景为 楼宇走廊。
切回 8891（融合页）确认其仍在正常运行且场景未被重置，证明两套验证环境使用独立的 Gazebo 进程、通信通道与输出目录。
第四步：录制建模结果并查看建图产物
在 8892 页面点击 ● 录制数据，待建图充分展开后点击 ■ 停止录制。
产物自动保存在 outputs/modeling/<时间戳>_<场景>/，除通用视频与日志外，还包含建模专属产物：
map.png：垂直翻转后的直观 2D 占据栅格可视化图。
occupancy.npy：原始占据数组（未知 -1，已知 0～100，第一行对应最小 y）。
dynamic_tracks.jsonl：逐帧动态目标位置与速度轨迹。
scene_changes.jsonl：栅格新增/清空及目标出现/移动/丢失的时序变化事件流。
scene_reference.json：场景静态结构参考布局（用于评估对照）。

【截图 22】建模环境录制产物与 map.png 展示截图

截取内容：打开录制目录中的 map.png 图片，并附带终端或文件管理器显示的 outputs/modeling/<时间戳>_building_rooms/ 文件列表。
第四章 其他功能与扩展使用

本章介绍平台面向工程验收、ROS 2 联调与实机接入的高级功能及常见问题排查方法。

4.1 实机只读联动与状态同步（可选，8991 / 8992）

当工作站通过有线网口与真实 Unitree Go2 连通，且机载端已正常启动 RealSense D435i、Livox MID360 驱动及底盘状态发布时，可使用平台独立的实机只读展示入口（全程仅订阅数据，不发布任何控制命令，不改变 Go2 驱动状态）。

1. 网络与启动命令

先核对有线 CycloneDDS 配置文件 configs/real_go2_wired_cyclonedds.xml 中的本机网卡名（当前记录为 enxec1ac312a316）和 Go2 IP（当前记录为 192.168.123.18），然后执行：

bash
cd /home/jyfight/virtual_env
GO2_DDS_CONFIG="$PWD/configs/real_go2_wired_cyclonedds.xml" bash start_real_environments.sh
实机感知页：http://127.0.0.1:8991
实机环境与状态页：http://127.0.0.1:8992
如需后台运行与安全停止：
bash
GO2_DDS_CONFIG="$PWD/configs/real_go2_wired_cyclonedds.xml" bash start_real_environments.sh --background
bash stop_real_environments.sh

【截图 23】实机只读双面板启动终端图（有实机条件时截取）

截取内容：终端运行 start_real_environments.sh 后的输出界面，显示两个实机入口共占单路只读接收器。
2. 实机页面核心功能（web/real.html）

进入 8991 或 8992 后，页面结构与仿真页一脉相承，并针对真实硬件做了明确门控与提示：

工具栏：传感器参数与记录 ↗、切换模型视角、清空本页估计（仅清空本页局部体素与轨迹，不影响另一页）、● 录制数据（实机不支持仿真暂停/切换虚拟场景）。
4 项实机指标卡：彩色图像 Hz、MID360 点云 Hz 与点数、机身里程计 Hz 与位姿、当前检测到的行人（由本地 CPU YOLOv8n-seg TorchScript 实时推理，两页共享单帧推理缓存）。
处理条件就绪徽章栏：逐项以绿/橙色标示 图像、MID360、位姿、关节、深度对齐、雷达相机外参、融合、世界跟踪、世界点云 是否满足坐标与时钟同步条件（例如外参未实验标定或时钟偏移超阈值时，系统保持诚实门控不伪造融合结果）。
核心视图卡片：
相机与感知结果（显示 YOLOv8n-seg 行人框、置信度及相机坐标距离）
Go2 机身与关节同步（由真实 /lowstate 12 关节与 /utlidar/robot_odom 位姿驱动的无物理步进被动模型）
实际点云（支持按钮切换 MID360 原始 与 里程计累计 最近 30 秒 0.15 m 端点体素图）
实际深度（工作站按真实内参与 D435i 内部 TF 本地对齐后的深度图，0–10 米）
输入状态、坐标、时钟与保存、实际图像检测结果 与 世界坐标跟踪 详情表。

【截图 24】实机感知页（8991）与实机环境状态页（8992）运行界面图（有实机条件时截取）

截取内容：截取 http://127.0.0.1:8991 检测到真实行人并显示各话题在线频率/就绪徽章的画面，以及 http://127.0.0.1:8992 的 Go2 机身同步模型与里程计累计点云画面。
4.2 命令行无界面录制与全场景批量验收

如需在无浏览器场景下自动化录制长时视频或生成验收报告，可直接使用命令行入口：

bash
# 命令行录制：感知融合环境 · 周界巡逻 · 20 仿真秒
bash run_gazebo.sh --environment fusion --scene perimeter --no-server --record --duration 20
# 命令行录制：环境建模环境 · 多房间探测 · 170 仿真秒（可加 --fast 取消实时限速）
bash run_gazebo.sh --environment modeling --scene building_rooms --no-server --record --duration 170 --output outputs/manual_rooms_demo
# 一键批量执行“两套环境 × 三张地图”共 6 组原生 Gazebo 验收并输出汇总 JSON
.venv/bin/python scripts/validate_gazebo.py --duration 20 --report outputs/acceptance_run_01/validation.json

提示：--output 必须与 --record 同时使用且目标目录不能已存在，重复运行请更换目录名。

【截图 25】命令行批量验收脚本 validate_gazebo.py 运行完成截图

截取内容：终端执行 .venv/bin/python scripts/validate_gazebo.py --duration 20 ... 结束后的汇总输出，展示 6 组场景均通过检查。
4.3 ROS 2 标准话题输出与旧版 MuJoCo 后端兼容
开启仿真 ROS 2 标准消息输出：在启动命令追加 --ros，即可将仿真 RGB、对齐深度、640×480 16UC1 原始深度、CameraInfo、/livox/lidar、/odom、/joint_states、/tf、/tf_static、/sim/tracks、/sim/track_markers 及 /map 发布到隔离的本地 ROS 域（融合域 43、建模域 44），可用 rviz2 -d configs/demo.rviz 或 bash scripts/check_ros.sh 查验。
bash
bash environments/modeling/run.sh --ros
显式切换旧版 MuJoCo 后端（仅兼容用途）：
bash
bash run_demo.sh --engine mujoco --config configs/sensors.yaml --scene corridor

【截图 26】ROS 2 话题检查或 RViz2 订阅仿真数据画面（可选）

截取内容：执行 bash scripts/check_ros.sh 通过的终端画面，或使用 rviz2 -d configs/demo.rviz 查看到仿真点云/地图/TF 的画面。
4.4 常见问题排查
常见现象	可能原因与处理建议
启动提示 端口 8891 / 8892 无法使用	已有仿真实例正在运行；先打开对应网页确认，或使用 --port 8893 指定空闲端口
页面一直显示 正在加载	查看启动终端是否有 Gazebo、EGL 驱动或模型缺失报错；核对 gazebo/build/libgo2_twin.so 是否存在
报错 Gazebo CameraInfo differs from configured intrinsics	configs/sensors_gazebo.yaml 中内参与分辨率配置不自洽，请核对修改并重启
报错 Simulation separation guard	机器人与动态目标（或目标之间）实际净间距低于安全阈值导致急停，请检查场景 JSON 中的 robot_route_m、actors 与 separation 配置
修改配置文件后网页参数未变	仅刷新浏览器不会重载配置，需先 Ctrl+C 停止进程后重新启动
图形渲染慢或实时倍率远低于 1.0	检查 GPU 驱动/EGL 是否生效，并关闭同时运行的其他高负载 3D 渲染进程
感知融合页录制目录中没有 map.png / occupancy.npy	正常现象；占据地图产物仅由 8892 环境建模入口生成
实机页 融合 或 世界跟踪 显示 等待	核对实机与工作站时钟同步状态及外参标定状态，详细依据可在 /sensors 页面核查
附录：手册配套截图清单汇总表

为方便对照本手册逐一截取配图并排版生成正式 Word 文档，下表汇总了全文所有建议截图（标注“核心必截”的共 19 张，标注“按需可选”的共 7 张）：

编号	所在章节	优先级	截取窗口 / 地址	画面状态与截取要点	建议文件名
图 1	第一章 概述	核心必截	浏览器 8891 + 8892	两套环境正常运行全景/并排效果，状态为 仿真运行中	01_platform_overview.png
图 2	1.1.2 安装	核心必截	终端	执行 bash scripts/setup.sh 结束提示 环境就绪	02_setup_python_env.png
图 3	1.1.3 安装	核心必截	终端	安装 Gazebo Fortress 完成或 ign gazebo --version 输出	03_install_gazebo.png
图 4	1.1.4 编译	核心必截	终端	bash scripts/build_gazebo.sh 构建成功并列出 libgo2_twin.so	04_build_plugin.png
图 5	1.1.5 自检	核心必截	终端	MUJOCO_GL=egl .venv/bin/python -m pytest -q 全部 passed	05_pytest_passed.png
图 6	1.2.1 启动	核心必截	终端	bash start_environments.sh 启动并输出 8891 / 8892 地址	06_start_environments.png
图 7	1.3 主界面	核心必截	http://127.0.0.1:8891	整页全貌，后期标注①状态栏、②工具栏、③指标卡、④视图区	07_main_ui_annotated.png
图 8	1.3 主界面	核心必截	http://127.0.0.1:8891	顶部标题、状态徽章与整行工具栏局部特写	08_toolbar_closeup.png
图 9	1.3 主界面	核心必截	http://127.0.0.1:8891	4 张实时指标卡片特写（含有效时间、行程、跟踪/融合数、点数）	09_metrics_cards.png
图 10	1.4 模块概览	核心必截	http://127.0.0.1:8892	建模环境主界面，体现 环境占据地图 置顶布局	10_modeling_main_ui.png
图 11	2.1 参数页	核心必截	http://127.0.0.1:8891/sensors	/sensors 顶部按钮、状态徽章、4 张硬件卡与运行状态条	11_sensors_page_top.png
图 12	2.1 参数页	核心必截	http://127.0.0.1:8891/sensors	实机记录与仿真配置 完整对照表	12_sensors_comparison_table.png
图 13	2.1 参数页	核心必截	http://127.0.0.1:8891/sensors	展开变换矩阵/内参详情 + 实际雷达投影检查图 + 证据下载区	13_sensors_details_projection.png
图 14	2.2 配置文件	按需可选	编辑器 / 终端	configs/sensors_gazebo.yaml 或 perimeter.json 关键字段片段	14_config_files.png
图 15	3.1 第一步	核心必截	http://127.0.0.1:8891	进入周界巡逻场景并正常行走的初始运行界面	15_fusion_step1_running.png
图 16	3.1 第二步	核心必截	http://127.0.0.1:8891	场景下拉框展开图（16a）+ 切换机载视角后的视图对比（16b）	16a_scene_select.png / 16b_onboard_view.png
图 17	3.1 第三步	核心必截	http://127.0.0.1:8891	相机融合检测框（含绿点与 L:N）+ 深度图 + 目标跟踪表联动图	17_fusion_detection_tracking.png
图 18	3.1 第四步	核心必截	http://127.0.0.1:8891	旋转缩放后的 3D 点云与绿色轨迹、黄色机器人点视图	18_pointcloud_interactive.png
图 19	3.1 第五步	按需可选	http://127.0.0.1:8891	点击 暂停 后顶部显示 已暂停 与 继续 按钮的局部图	19_paused_state.png
图 20	3.1 第六步	核心必截	8891 + 终端/播放器	■ 停止录制 高亮与保存路径（20a）+ 录制目录产物/视频播放（20b）	20a_recording_active.png / 20b_fusion_outputs.png
图 21	3.2 第二步	核心必截	http://127.0.0.1:8892	多房间探测运行 30s+ 后的占据地图轮廓、已观测格数与变化事件	21_modeling_map_building.png
图 22	3.2 第四步	核心必截	图片查看器 + 终端	建模录制产物 map.png 与 outputs/modeling/... 文件清单	22_modeling_outputs_map.png
图 23	4.1 实机启动	按需可选	终端	运行 start_real_environments.sh 启动实机只读双面板（需连实机）	23_real_start_terminal.png
图 24	4.1 实机页面	按需可选	8991 / 8992	实机行人检测、就绪徽章、被动 Go2 模型与点云/体素画面（需连实机）	24a_real_fusion.png / 24b_real_modeling.png
图 25	4.2 批量验收	按需可选	终端	scripts/validate_gazebo.py 六组场景验收通过的终端汇总	25_validate_gazebo_cli.png
图 26	4.3 ROS 2	按需可选	终端 / RViz2	bash scripts/check_ros.sh 或 rviz2 -d configs/demo.rviz 画面	26_ros2_rviz_check.png