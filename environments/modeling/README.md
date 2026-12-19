# modeling 验证环境（V0.5 基础版）

默认采用 MuJoCo + Go2，保留一个基础任务场景。

```bash
bash environments/modeling/run.sh
```

页面：http://127.0.0.1:8892 。模块在后端固定，可暂停、重置和录制。

配置：`environment.json` 与 `../../configs/sensors.yaml`。输出：`../../outputs/modeling/`。
