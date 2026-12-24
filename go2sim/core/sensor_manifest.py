"""Read-only sensor records exposed by the local simulation and real dashboards."""
from datetime import datetime
from zoneinfo import ZoneInfo
import json
import numpy as np
import yaml
from .calibration import sensor_comparison
from .world import ROOT

ALIGNMENT = ROOT / 'outputs/sensor_alignment_20261114'


def record_files(cfg):
    camera = cfg['camera']
    out = {}
    candidates = {
        'capture': (camera['calibration']['source'], '实机话题与 CameraInfo 记录', 'application/json'),
        'driver': (camera['calibration'].get('driver_source'), '实机驱动生效参数', 'application/json'),
        'mounting': (ALIGNMENT / 'user_mounting_transform.json', '用户确认的安装关系', 'application/json'),
        'projection': (ALIGNMENT / 'real_projection/report.json', '实机投影诊断记录', 'application/json'),
        'projection-preview': (ALIGNMENT / 'real_projection/00_projection.jpg', '实机雷达投影图', 'image/jpeg'),
        'simulation': (ALIGNMENT / 'validation.json', '新参数仿真验证记录', 'application/json'),
    }
    for name, (value, label, mime) in candidates.items():
        if not value:
            continue
        path = (ROOT / value).resolve()
        if path.is_relative_to(ROOT / 'outputs') and path.is_file():
            out[name] = dict(path=path, label=label, mime=mime)
    return out


def sensor_manifest(state=None, runtime_config=None):
    cfg = yaml.safe_load((ROOT / 'configs/sensors_gazebo.yaml').read_text())
    evidence = json.loads((ROOT / cfg['camera']['calibration']['source']).read_text())
    sources = {r['topic']: r for r in evidence['sources']}
    drivers = json.loads((ROOT / cfg['camera']['calibration']['driver_source']).read_text())

    def camera(topic):
        record = sources[topic]
        m = record['last_message']
        return dict(
            width=m['width'], height=m['height'],
            K=np.array(m['k']).reshape(3, 3).tolist(),
            D=m['d'], R=np.array(m['r']).reshape(3, 3).tolist(),
            P=np.array(m['p']).reshape(3, 4).tolist(),
            distortion_model=m['distortion_model'], frame=m['frame_id'],
            received_hz=record['measured_hz'],
        )

    rgb = camera('/camera/color/camera_info')
    depth = camera('/camera/depth/camera_info')
    li = sources['/livox/lidar']
    stamp = evidence.get('captured_at_utc')
    captured = datetime.fromisoformat(stamp).astimezone(ZoneInfo('Asia/Shanghai')).strftime('%Y-%m-%d %H:%M:%S') if stamp else '未知'
    s = state or {}
    is_real = s.get('source') == 'real'
    actual = s.get('sensor', {}) if s.get('engine') == 'Gazebo Fortress 6' else {}
    files = record_files(cfg)
    projection = json.loads(files['projection']['path'].read_text()) if 'projection' in files else None
    mounting_record = json.loads(files['mounting']['path'].read_text()) if 'mounting' in files else None
    return dict(
        captured_at=captured, timezone='Asia/Shanghai', measurement_seconds=evidence['measurement_seconds'],
        camera_model=drivers.get('usb_products', []), rgb=rgb, depth=depth,
        driver_camera=drivers['nodes']['/camera/camera']['parameters'],
        lidar=dict(
            model='Livox MID360', frame=li['last_message']['frame_id'],
            points=li['last_message']['points'], received_hz=li['measured_hz'],
            fields=li['last_message']['fields'],
            configured_hz=drivers['nodes']['/livox_lidar_publisher']['parameters']['publish_freq'],
        ),
        mounting=cfg.get('relative_camera_lidar'),
        mounting_record=mounting_record,
        simulation_configuration=cfg,
        comparison=(
            lambda c: dict(
                overall='matched_parameters_only',
                source=c.get('source'),
                rows=[
                    r for r in c['rows']
                    if r.get('status', '').startswith('matched')
                    or r.get('status') in ('runtime_verified', 'user_confirmed_config_matched')
                ],
            )
        )(sensor_comparison(cfg, ROOT, s)),
        runtime=dict(
            source='real' if is_real else 'simulation',
            status=s.get('status', 'unavailable'),
            engine=s.get('engine'),
            sensor=actual,
            streams=s.get('streams'),
            active_mounting=(runtime_config or {}).get('relative_camera_lidar') or (runtime_config or {}).get('extrinsics'),
            simulation_matches_saved=bool(
                actual and actual.get('camera_hz') == cfg['camera']['update_rate_hz']
                and actual.get('raw_depth')
                and np.allclose(actual['K'], np.array(rgb['K']), atol=1e-5, rtol=0)
                and all((runtime_config or {}).get(k) == cfg.get(k) for k in ('camera', 'lidar', 'relative_camera_lidar', 'simulation'))
            ),
        ),
        projection=projection,
        downloads=[dict(id=key, label=value['label'], url='/sensor-records/' + key) for key, value in files.items() if value['mime'] == 'application/json'],
        projection_image='/sensor-records/projection-preview' if 'projection-preview' in files else None,
    )
