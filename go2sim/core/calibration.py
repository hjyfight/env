"""Evidence-backed sensor comparison; unknown measurements never count as matched."""
from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation
from .sensor_alignment import intrinsics, color_from_depth


def sensor_comparison(cfg, root, runtime=None):
    camera, lidar = cfg['camera'], cfg['lidar']
    source = camera.get('calibration', {}).get('source')
    reference = None
    sources = {}
    driver = {}
    if source:
        evidence = json.loads((Path(root) / source).read_text())
        sources = {s['topic']: s for s in evidence['sources']}
        reference = next(s for s in evidence['sources'] if s['topic'] == camera['calibration']['topic'])
    driver_source = camera.get('calibration', {}).get('driver_source')
    if driver_source:
        driver = json.loads((Path(root) / driver_source).read_text()).get('nodes', {})
    rows = []

    def row(parameter, simulated, measured=None, status='pending', note=''):
        rows.append(dict(parameter=parameter, simulated=simulated, measured=measured, status=status, note=note))

    actual = (runtime or {}).get('sensor', {})
    measured = reference['last_message'] if reference else None
    size = [camera['width'], camera['height']]
    real_size = [measured['width'], measured['height']] if measured else None
    row('RGB resolution', size, real_size, 'matched_record' if size == real_size else 'pending')
    k = camera.get('intrinsics')
    matrix = [[k['fx'], 0, k['cx']], [0, k['fy'], k['cy']], [0, 0, 1]] if k else None
    real_k = np.array(measured['k']).reshape(3, 3).tolist() if measured else None
    match = matrix is not None and real_k is not None and np.allclose(matrix, real_k, atol=1e-6, rtol=0)
    row('RGB intrinsics K', matrix, real_k, 'matched_record' if match else 'pending', source or 'No measurement source')
    reported = actual.get('K')
    row('Gazebo CameraInfo K', reported, real_k,
        'runtime_verified' if reported is not None and real_k is not None and np.allclose(reported, real_k, atol=1e-5, rtol=0) else 'pending')
    camera_params = driver.get('/camera/camera', {}).get('parameters', {})
    profile = camera_params.get('rgb_camera.profile', '')
    hardware_hz = float(profile.split('x')[-1]) if profile else None
    row('RGB rate Hz', camera.get('update_rate_hz', cfg['simulation']['sensor_hz']), hardware_hz,
        'matched_driver_parameter' if hardware_hz == camera.get('update_rate_hz') else 'receiver_reference',
        'Active RGB profile; receiver frequency and packet loss are separate observations')
    row('Native RGB measured rate Hz', actual.get('native_rates_hz', {}).get('rgb'),
        sources.get('/camera/color/image_raw', {}).get('measured_hz'),
        'runtime_observation' if actual else 'pending')
    real_d = measured.get('d') if measured else None
    sim_d = camera.get('distortion_coefficients', [0.] * 5)
    row('RGB distortion', dict(model=camera.get('distortion_model', 'plumb_bob'), D=sim_d),
        dict(model=measured.get('distortion_model'), D=real_d) if measured else None,
        'matched_record' if real_d == sim_d and not any(sim_d) else 'pending',
        'Ideal pinhole matches the zero distortion coefficients reported by this driver; not a lens-error calibration')
    d = camera.get('raw_depth')
    real_depth = sources.get('/camera/depth/camera_info', {}).get('last_message')
    if d:
        dk = intrinsics(d).tolist()
        real_dk = np.array(real_depth['k']).reshape(3, 3).tolist() if real_depth else None
        row('Raw depth resolution', [d['width'], d['height']], [real_depth['width'], real_depth['height']] if real_depth else None,
            'matched_record' if real_depth and [d['width'], d['height']] == [real_depth['width'], real_depth['height']] else 'pending')
        row('Raw depth intrinsics K', dk, real_dk, 'matched_record' if real_dk is not None and np.allclose(dk, real_dk, atol=1e-6, rtol=0) else 'pending')
        raw_actual = actual.get('raw_depth') or {}
        row('Gazebo raw depth CameraInfo K', raw_actual.get('K'), real_dk,
            'runtime_verified' if raw_actual.get('K') is not None and real_dk is not None and np.allclose(raw_actual['K'], real_dk, atol=1e-5, rtol=0) else 'pending')
        transforms = sources.get('/tf_static', {}).get('transforms', {})
        recorded = {name: {key: transforms['camera_' + name + '_frame'][key] for key in ('translation', 'quaternion_xyzw')}
                    for name in ('color', 'depth') if 'camera_' + name + '_frame' in transforms}
        row('Camera internal transforms', camera.get('internal_transforms'), recorded, 'matched_record' if camera.get('internal_transforms') == recorded else 'pending')
        row('Depth alignment transform', actual.get('color_from_depth'), color_from_depth(camera).tolist(),
            'runtime_verified' if actual.get('color_from_depth') is not None and np.allclose(actual['color_from_depth'], color_from_depth(camera), atol=1e-6, rtol=0) else 'pending')
        row('Raw depth encoding / scale', dict(encoding=d['encoding'], metres_per_unit=d['depth_scale_m']),
            sources.get('/camera/depth/image_rect_raw', {}).get('last_message', {}).get('encoding'),
            'encoding_matched_scale_convention', d.get('scale_status', ''))
    row('Depth physical response', 'ideal rendered raw depth projected into RGB', status='approximation', note='Stereo failures, holes, exposure and noise have not been calibrated')
    row('Camera pose relative to base', dict(position=camera['position'], rpy_deg=camera['rpy_deg']), note='Approximate camera_link anchor; requires measured Go2 mounting transform')
    row('LiDAR pose relative to base', dict(position=lidar['position'], rpy_deg=lidar['rpy_deg']), note='Derived from approximate camera anchor and user-confirmed relative mounting transform')
    relation = cfg.get('relative_camera_lidar')
    if relation:
        Rbc = Rotation.from_euler('xyz', camera['rpy_deg'], degrees=True).as_matrix()
        Rbl = Rotation.from_euler('xyz', lidar['rpy_deg'], degrees=True).as_matrix()
        relative = dict(translation=(Rbl.T @ (np.array(camera['position']) - lidar['position'])).tolist(), rotation_matrix=(Rbl.T @ Rbc).tolist())
        expected = dict(translation=relation['translation'], rotation_matrix=Rotation.from_quat(relation['quaternion_xyzw']).as_matrix().tolist())
        match = np.allclose(relative['translation'], expected['translation'], atol=1e-8) and np.allclose(relative['rotation_matrix'], expected['rotation_matrix'], atol=1e-8)
        row('LiDAR to camera_link mounting', relative, expected, 'user_confirmed_config_matched' if match and relation.get('confirmed') else 'pending',
            'Parent livox_frame, child camera_link; metres, radians, x-forward/y-left/z-up. Projection accuracy not yet calibrated.')
    row('LiDAR scan', [lidar['horizontal_samples'], lidar['vertical_samples']], 'Livox MID360 non-repetitive scan', 'approximation', 'Uniform GPU ray grid; not the Livox scan trajectory')
    lidar_hz = driver.get('/livox_lidar_publisher', {}).get('parameters', {}).get('publish_freq')
    row('LiDAR rate Hz', lidar.get('update_rate_hz', cfg['simulation']['sensor_hz']), lidar_hz,
        'matched_driver_parameter' if lidar_hz == lidar.get('update_rate_hz') else 'configured', note='Native sensor rate; fusion/ROS stream selects scans at RGB cadence. Scan pattern/packet details remain approximate.')
    row('Native LiDAR measured rate Hz', actual.get('native_rates_hz', {}).get('lidar'), sources.get('/livox/lidar', {}).get('measured_hz'),
        'runtime_observation' if actual else 'pending')
    row('Sensor timestamp difference seconds', actual.get('sync_error_seconds'), status='runtime_observation' if actual else 'pending')
    base_measured = camera.get('calibration', {}).get('extrinsics_status') == 'measured'
    rel_calibrated = bool(relation and relation.get('calibrated'))
    missing = []
    if not base_measured:
        missing.append('Measured camera/LiDAR mounting in Go2 base_link')
    if not rel_calibrated:
        missing.append('Experimental validation of user-provided relative extrinsics')
    missing.extend([
        'Depth/stereo physical-response calibration',
        'MID360 scan pattern, point fields and noise validation',
    ])
    overall = 'calibrated_with_sim_approximations' if (base_measured and rel_calibrated) else 'partial_not_calibrated'
    return dict(
        overall=overall,
        source=source,
        rows=rows,
        missing=missing,
    )
