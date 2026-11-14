"""Subscribe to real Go2 data. This module has no motion or sensor-control API."""
from __future__ import annotations

import threading
import time
from .real_data import (InputBuffer, TransformGraph, stamp_seconds, decode_image,
                        decode_cloud, camera_metadata)


class RealInput:
    def __init__(self, cfg):
        import rclpy
        from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
        from rclpy.signals import SignalHandlerOptions
        from sensor_msgs.msg import Image, CameraInfo, PointCloud2
        from nav_msgs.msg import Odometry
        from tf2_msgs.msg import TFMessage
        from rosidl_runtime_py.utilities import get_message
        self.rclpy = rclpy; self.cfg = cfg
        self.buffer = InputBuffer(cfg['buffer_seconds']); self.transforms = TransformGraph()
        for item in cfg.get('extrinsics', []):
            if item.get('calibrated') is True or item.get('confirmed') is True:
                self.transforms.add(item['parent'],item['child'],item['translation'],item['quaternion_xyzw'])
        rclpy.init(args=[],signal_handler_options=SignalHandlerOptions.NO)
        self.node = rclpy.create_node('go2_passive_real_input',enable_rosout=False,start_parameter_services=False)
        qos = QoSProfile(depth=5,reliability=ReliabilityPolicy.BEST_EFFORT)
        self.subscriptions = []
        self.type_loader = get_message; self.sensor_qos = qos; self.custom_missing = {}
        try:
            for key,typ in [('rgb',Image),('color_info',CameraInfo),('depth',Image),
                            ('depth_info',CameraInfo),('lidar',PointCloud2),('map_cloud',PointCloud2),('odom',Odometry)]:
                topic = cfg['topics'].get(key)
                if topic:
                    self.subscriptions.append(self.node.create_subscription(typ,topic,self.callback(key),qos))
            for key,typ in [('joints','unitree_go/msg/LowState'),('sport','unitree_go/msg/SportModeState')]:
                if cfg['topics'].get(key):
                    self.custom_missing[key] = typ
            self.subscribe_custom()
            for topic in ('/tf','/tf_static'):
                tqos = QoSProfile(depth=50,reliability=ReliabilityPolicy.RELIABLE if topic=='/tf_static' else ReliabilityPolicy.BEST_EFFORT,
                                   durability=DurabilityPolicy.TRANSIENT_LOCAL if topic=='/tf_static' else DurabilityPolicy.VOLATILE)
                self.subscriptions.append(self.node.create_subscription(TFMessage,topic,lambda msg,static=topic=='/tf_static':self.tf_callback(msg,static),tqos))
            self.stop = threading.Event(); self.failure = None
            self.thread = threading.Thread(target=self.spin,name='real-dds-input',daemon=True); self.thread.start()
        except Exception:
            self.node.destroy_node(); rclpy.try_shutdown(); raise

    def subscribe_custom(self):
        for key,name in list(self.custom_missing.items()):
            try:
                typ = self.type_loader(name)
                self.subscriptions.append(self.node.create_subscription(typ,self.cfg['topics'][key],self.callback(key),self.sensor_qos))
                del self.custom_missing[key]
            except (ImportError,AttributeError,ValueError) as exc:
                self.buffer.report_error(key,f'Unitree 消息包尚不可用：{exc}')

    def callback(self, key):
        def receive(msg):
            now = time.monotonic()
            try:
                if key in ('rgb','depth'):
                    if key=='depth' and msg.encoding not in ('16UC1','32FC1','mono16'):
                        raise ValueError('Depth topic must use 16UC1 or 32FC1')
                    value = decode_image(msg,self.cfg['depth_scale'])
                    if key=='rgb' and value.ndim!=3:
                        raise ValueError('RGB topic does not contain a colour image')
                elif key.endswith('info'):
                    value = camera_metadata(msg)
                elif key in ('lidar','map_cloud'):
                    value = decode_cloud(msg,self.cfg['max_cloud_points'])
                elif key=='odom':
                    p=msg.pose.pose.position; q=msg.pose.pose.orientation
                    value=dict(position=[p.x,p.y,p.z],quaternion_xyzw=[q.x,q.y,q.z,q.w],child_frame=msg.child_frame_id)
                elif key=='joints':
                    q=msg.imu_state.quaternion
                    value=dict(positions=[float(m.q) for m in msg.motor_state[:12]],quaternion_xyzw=[float(q[1]),float(q[2]),float(q[3]),float(q[0])])
                else:
                    q=msg.imu_state.quaternion
                    value=dict(position=[float(p) for p in msg.position],quaternion_xyzw=[float(q[1]),float(q[2]),float(q[3]),float(q[0])])
                self.buffer.push(key,value,stamp_seconds(msg),getattr(getattr(msg,'header',None),'frame_id',''),now)
            except Exception as exc:
                self.buffer.report_error(key,f'{type(exc).__name__}: {exc}')
        return receive

    def tf_callback(self, msg, static):
        now = time.monotonic()
        try:
            for t in msg.transforms:
                p=t.transform.translation; q=t.transform.rotation
                self.transforms.add(t.header.frame_id,t.child_frame_id,[p.x,p.y,p.z],[q.x,q.y,q.z,q.w],
                                    None if static else stamp_seconds(t),None if static else now)
            self.buffer.push('tf_static' if static else 'tf',len(msg.transforms),None,'',now)
        except Exception as exc:
            self.buffer.report_error('tf',exc)

    def spin(self):
        retry = time.monotonic()+2
        try:
            while not self.stop.is_set():
                self.rclpy.spin_once(self.node,timeout_sec=.05)
                if self.custom_missing and time.monotonic()>retry:
                    self.subscribe_custom(); retry=time.monotonic()+2
        except Exception as exc:
            self.failure = f'{type(exc).__name__}: {exc}'

    def close(self):
        self.stop.set(); self.thread.join(timeout=3)
        self.node.destroy_node(); self.rclpy.try_shutdown()
