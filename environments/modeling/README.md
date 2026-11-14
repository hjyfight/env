# 环境感知与建模验证环境

默认采用 Gazebo Fortress + Go2，场景为周界巡逻、楼宇走廊、多房间探测。

```bash
bash environments/modeling/run.sh
```

页面：http://127.0.0.1:8892 。模块在后端固定，可独立切换场景、暂停和录制。

配置：`environment.json` 与 `../../configs/sensors_gazebo.yaml`。输出：`../../outputs/modeling/`。

[搭建报告](../../docs/虚拟仿真环境搭建报告.md) · [六组验证记录](../../docs/两套环境三场景验证.md)。真实场地、安装外参及 MID360 扫描模型仍待实测核验。

四个页面现均有“传感器参数与记录”入口（`/sensors`），支持查看实机内参、6/10 Hz 频率、用户确认的相对安装及 JSON 下载。见 [本次对齐记录](../../docs/传感器参数对齐记录_20261114.md)。
