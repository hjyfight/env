"""Optional ROS 2 standard-message output; no physical-robot control connection."""
import json
import numpy as np


class RosBridge:
    def __init__(self):
        import rclpy
        from rclpy.node import Node
        from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
        from sensor_msgs.msg import Image, CameraInfo, PointCloud2, JointState
        from nav_msgs.msg import Odometry, OccupancyGrid
        from rosgraph_msgs.msg import Clock
        from geometry_msgs.msg import PoseStamped
        from std_msgs.msg import String
        from visualization_msgs.msg import MarkerArray
        from tf2_ros import TransformBroadcaster, StaticTransformBroadcaster
        self.rclpy = rclpy
        rclpy.init()
        self.node = Node('go2_pure_simulation')
        self.types = dict(
            Image=Image, CameraInfo=CameraInfo, PointCloud2=PointCloud2, JointState=JointState,
            Odometry=Odometry, OccupancyGrid=OccupancyGrid, Clock=Clock, PoseStamped=PoseStamped,
            String=String, MarkerArray=MarkerArray,
        )
        topics = {
            'rgb': (Image, '/camera/color/image_raw'),
            'depth': (Image, '/camera/aligned_depth_to_color/image_raw'),
            'info': (CameraInfo, '/camera/color/camera_info'),
            'depth_info': (CameraInfo, '/camera/aligned_depth_to_color/camera_info'),
            'lidar': (PointCloud2, '/livox/lidar'),
            'odom': (Odometry, '/odom'),
            'pose': (PoseStamped, '/go2/pose'),
            'joints': (JointState, '/joint_states'),
            'clock': (Clock, '/clock'),
            'tracks': (String, '/sim/tracks'),
            'markers': (MarkerArray, '/sim/track_markers'),
        }
        self.pub = {key: self.node.create_publisher(typ, topic, 10) for key, (typ, topic) in topics.items()}
        self.pub['raw_depth'] = self.node.create_publisher(Image, '/camera/depth/image_rect_raw', 10)
        self.pub['raw_depth_info'] = self.node.create_publisher(CameraInfo, '/camera/depth/camera_info', 10)
        self.pub['map'] = self.node.create_publisher(
            OccupancyGrid, '/map',
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE),
        )
        self.tf = TransformBroadcaster(self.node)
        self.static_tf = StaticTransformBroadcaster(self.node)

    @staticmethod
    def stamp(t):
        from builtin_interfaces.msg import Time
        ns = round(t * 1e9)
        return Time(sec=ns // 10**9, nanosec=ns % 10**9)

    def send(self, frame, state, sim):
        from std_msgs.msg import Header
        from geometry_msgs.msg import TransformStamped
        from sensor_msgs.msg import PointField
        from visualization_msgs.msg import Marker, MarkerArray
        from scipy.spatial.transform import Rotation
        stamp = self.stamp(frame.time)

        def header(name, t=None):
            return Header(stamp=stamp if t is None else self.stamp(t), frame_id=name)

        clock = self.types['Clock']()
        clock.clock = stamp
        self.pub['clock'].publish(clock)
        for key, arr, encoding in [('rgb', frame.rgb, 'rgb8'), ('depth', frame.depth.astype('<f4'), '32FC1')]:
            msg = self.types['Image']()
            msg.header = header('camera_color_optical_frame')
            msg.height, msg.width = arr.shape[:2]
            msg.encoding = encoding
            msg.is_bigendian = 0
            msg.step = arr.strides[0]
            msg.data = arr.tobytes()
            self.pub[key].publish(msg)
        info = self.types['CameraInfo']()
        info.header = header('camera_color_optical_frame')
        info.height, info.width = frame.depth.shape
        info.distortion_model = 'plumb_bob'
        info.d = [0.] * 5
        info.k = frame.K.ravel().tolist()
        info.r = np.eye(3).ravel().tolist()
        info.p = np.column_stack([frame.K, np.zeros(3)]).ravel().tolist()
        self.pub['info'].publish(info)
        self.pub['depth_info'].publish(info)
        if frame.raw_depth is not None:
            config = sim.cfg['camera']['raw_depth']
            arr = np.ascontiguousarray(np.clip(np.rint(frame.raw_depth / config['depth_scale_m']), 0, 65535), dtype='<u2')
            raw = self.types['Image']()
            raw.header = header('camera_depth_optical_frame', frame.timestamps.get('depth'))
            raw.height, raw.width = arr.shape
            raw.encoding = '16UC1'
            raw.is_bigendian = 0
            raw.step = arr.strides[0]
            raw.data = arr.tobytes()
            self.pub['raw_depth'].publish(raw)
            ri = self.types['CameraInfo']()
            ri.header = raw.header
            ri.height, ri.width = arr.shape
            ri.distortion_model = config['distortion_model']
            ri.d = config['distortion_coefficients']
            ri.k = frame.raw_depth_K.ravel().tolist()
            ri.r = np.eye(3).ravel().tolist()
            ri.p = np.column_stack([frame.raw_depth_K, np.zeros(3)]).ravel().tolist()
            self.pub['raw_depth_info'].publish(ri)
        points = np.ascontiguousarray((frame.points - frame.lidar_origin) @ frame.lidar_rotation, dtype='<f4')
        cloud = self.types['PointCloud2']()
        cloud.header = header('livox_frame', frame.timestamps.get('lidar'))
        cloud.height = 1
        cloud.width = len(points)
        cloud.fields = [PointField(name=name, offset=i * 4, datatype=PointField.FLOAT32, count=1) for i, name in enumerate(['x', 'y', 'z'])]
        cloud.point_step = 12
        cloud.row_step = 12 * len(points)
        cloud.is_dense = True
        cloud.data = points.tobytes()
        self.pub['lidar'].publish(cloud)
        odom = self.types['Odometry']()
        odom.header = header('odom')
        odom.child_frame_id = 'base_link'
        p = odom.pose.pose.position
        p.x, p.y, p.z = map(float, sim.data.qpos[:3])
        q = odom.pose.pose.orientation
        q.w, q.x, q.y, q.z = map(float, sim.data.qpos[3:7])
        base_R = sim.data.xmat[sim.model.body('base').id].reshape(3, 3)
        v = odom.twist.twist.linear
        v.x, v.y, v.z = map(float, base_R.T @ sim.data.qvel[:3])
        w = odom.twist.twist.angular
        w.x, w.y, w.z = map(float, sim.data.qvel[3:6])
        self.pub['odom'].publish(odom)
        pose = self.types['PoseStamped']()
        pose.header = header('map')
        pose.pose = odom.pose.pose
        self.pub['pose'].publish(pose)
        transforms = []

        def transform(parent, child, pos, quat, t=None):
            tr = TransformStamped()
            tr.header = header(parent, t)
            tr.child_frame_id = child
            tr.transform.translation.x, tr.transform.translation.y, tr.transform.translation.z = map(float, pos)
            tr.transform.rotation.x, tr.transform.rotation.y, tr.transform.rotation.z, tr.transform.rotation.w = map(float, quat)
            return tr

        transforms.append(transform('map', 'odom', [0, 0, 0], [0, 0, 0, 1]))
        transforms.append(transform('odom', 'base_link', sim.data.qpos[:3], sim.data.qpos[[4, 5, 6, 3]]))
        if frame.lidar_base_pose is not None and frame.timestamps.get('lidar') != frame.time:
            lp = frame.lidar_base_pose
            transforms.append(transform('odom', 'base_link', lp[:3], lp[[4, 5, 6, 3]], frame.timestamps['lidar']))
        self.tf.sendTransform(transforms)
        cfg = sim.cfg
        static = [
            transform('base_link', 'camera_link', cfg['camera']['position'], Rotation.from_euler('xyz', cfg['camera']['rpy_deg'], degrees=True).as_quat()),
            transform('camera_link', 'camera_color_optical_frame', [0, 0, 0], Rotation.from_matrix(np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])).as_quat()),
            transform('base_link', 'livox_frame', cfg['lidar']['position'], Rotation.from_euler('xyz', cfg['lidar']['rpy_deg'], degrees=True).as_quat()),
        ]
        if cfg['camera'].get('internal_transforms'):
            static = [static[0], static[2]]
            optical = Rotation.from_matrix(np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])).as_quat()
            for kind, tr in cfg['camera']['internal_transforms'].items():
                static.append(transform('camera_link', f'camera_{kind}_frame', tr['translation'], tr['quaternion_xyzw']))
                static.append(transform(f'camera_{kind}_frame', f'camera_{kind}_optical_frame', [0, 0, 0], optical))
        self.static_tf.sendTransform(static)
        joints = self.types['JointState']()
        joints.header = header('base_link')
        joints.name = [sim.model.joint(i).name for i in range(1, sim.model.njnt)]
        joints.position = sim.data.qpos[7:].tolist()
        joints.velocity = sim.data.qvel[6:].tolist()
        self.pub['joints'].publish(joints)
        msg = self.types['String']()
        msg.data = json.dumps(dict(time=frame.time, tracks=state['tracks']))
        self.pub['tracks'].publish(msg)
        markers = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        markers.markers.append(clear)
        for tr in state['tracks']:
            marker = Marker()
            marker.header = header('map')
            marker.ns = 'tracks'
            marker.id = tr['id']
            marker.type = Marker.SPHERE
            marker.action = Marker.ADD
            marker.pose.position.x, marker.pose.position.y = tr['position']
            marker.pose.position.z = .6
            marker.pose.orientation.w = 1.
            marker.scale.x = marker.scale.y = .4
            marker.scale.z = 1.2 if tr['kind'] == 'person' else .6
            marker.color.r, marker.color.g, marker.color.b = (.2, .6, 1.) if tr['kind'] == 'person' else (1., .5, .1)
            marker.color.a = .85
            markers.markers.append(marker)
        self.pub['markers'].publish(markers)
        if sim.module != 'fusion':
            grid = self.types['OccupancyGrid']()
            grid.header = header('map')
            grid.info.resolution = sim.mapping.resolution
            grid.info.height, grid.info.width = sim.mapping.grid.shape
            grid.info.origin.position.x = sim.mapping.bounds[0]
            grid.info.origin.position.y = sim.mapping.bounds[2]
            grid.info.origin.orientation.w = 1.
            grid.data = sim.mapping.occupancy().ravel().tolist()
            self.pub['map'].publish(grid)
        self.rclpy.spin_once(self.node, timeout_sec=0)

    def close(self):
        self.node.destroy_node()
        self.rclpy.shutdown()
