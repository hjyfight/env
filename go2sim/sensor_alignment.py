"""Measured camera geometry and timestamp association, independent of ROS."""
import numpy as np
from scipy.spatial.transform import Rotation

OPTICAL_TO_LINK = np.array([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]])


def intrinsics(camera):
    k = camera['intrinsics']
    return np.array([[k['fx'], 0., k['cx']], [0., k['fy'], k['cy']], [0., 0., 1.]])


def camera_mount(camera, stream='color'):
    """Return the sensor's link-convention pose in base_link coordinates."""
    base_rotation = Rotation.from_euler('xyz', camera['rpy_deg'], degrees=True).as_matrix()
    internal = camera.get('internal_transforms', {}).get(stream, {})
    position = np.asarray(camera['position']) + base_rotation @ np.asarray(internal.get('translation', [0., 0., 0.]))
    rotation = base_rotation @ Rotation.from_quat(internal.get('quaternion_xyzw', [0., 0., 0., 1.])).as_matrix()
    return position, rotation


def color_from_depth(camera):
    color_p, color_R = camera_mount(camera, 'color')
    depth_p, depth_R = camera_mount(camera, 'depth')
    color_R = color_R @ OPTICAL_TO_LINK
    depth_R = depth_R @ OPTICAL_TO_LINK
    transform = np.eye(4)
    transform[:3, :3] = color_R.T @ depth_R
    transform[:3, 3] = color_R.T @ (depth_p - color_p)
    return transform


def select_capture(samples, states, last_stamp, depth_channel=2, lidar_tolerance=.015):
    """Associate each RGB frame with independent native sensor/pose timestamps.

    Wait for a LiDAR sample at or after the RGB stamp before choosing the nearest
    sample. This avoids selecting an older scan just because the next one has not
    arrived. Preserve each sensor's stamp; never relabel the scan as simultaneous.
    """
    if not states or any(not samples.get(k) for k in (1, depth_channel, 3, 4)):
        return None
    for stamp, rgb in samples[1]:
        if stamp <= last_stamp or samples[3][-1][0] < stamp:
            continue
        matches = {k: min(samples[k], key=lambda x: abs(x[0] - stamp)) for k in (depth_channel, 3, 4)}
        if any(abs(matches[k][0] - stamp) >= .015 for k in (depth_channel, 4)):
            continue
        if abs(matches[3][0] - stamp) > lidar_tolerance:
            continue
        camera_state = min(states, key=lambda x: abs(x[0] - stamp))
        lidar_state = min(states, key=lambda x: abs(x[0] - matches[3][0]))
        if max(abs(camera_state[0] - stamp), abs(lidar_state[0] - matches[3][0])) >= .01:
            continue
        return stamp, rgb, matches, camera_state, lidar_state
    return None
