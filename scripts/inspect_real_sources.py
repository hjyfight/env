"""Read-only ROS 2 graph and sensor-rate probe, compatible with Foxy/Python 3.8.

Run in the robot's sourced ROS environment, or send this file over SSH stdin.
No motion command or sensor configuration changes are made.
"""
import json
import argparse
from datetime import datetime, timezone
from pathlib import Path
import math
import socket
import statistics
import time
import rclpy
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from sensor_msgs.msg import Image, CameraInfo, PointCloud2, Imu
from nav_msgs.msg import Odometry
from geometry_msgs.msg import PoseStamped
from tf2_msgs.msg import TFMessage
from rosidl_runtime_py.utilities import get_message

TYPES={
    'sensor_msgs/msg/Image':Image,
    'sensor_msgs/msg/CameraInfo':CameraInfo,
    'sensor_msgs/msg/PointCloud2':PointCloud2,
    'sensor_msgs/msg/Imu':Imu,
    'nav_msgs/msg/Odometry':Odometry,
    'geometry_msgs/msg/PoseStamped':PoseStamped,
    'tf2_msgs/msg/TFMessage':TFMessage,
}

def metadata(msg):
    result={}
    if hasattr(msg,'header'):
        result['frame_id']=msg.header.frame_id
        result['stamp_seconds']=msg.header.stamp.sec+msg.header.stamp.nanosec/1e9
    if isinstance(msg,Image):
        result.update(width=msg.width,height=msg.height,encoding=msg.encoding,bytes=len(msg.data),step=msg.step)
    elif isinstance(msg,CameraInfo):
        result.update(width=msg.width,height=msg.height,k=list(msg.k),d=list(msg.d),
                      r=list(msg.r),p=list(msg.p),distortion_model=msg.distortion_model,
                      binning_x=msg.binning_x,binning_y=msg.binning_y,
                      roi=dict(x_offset=msg.roi.x_offset,y_offset=msg.roi.y_offset,
                               width=msg.roi.width,height=msg.roi.height,do_rectify=msg.roi.do_rectify))
    elif isinstance(msg,PointCloud2):
        result.update(points=msg.width*msg.height,fields=[field.name for field in msg.fields],bytes=len(msg.data),
                      width=msg.width,height=msg.height,point_step=msg.point_step,row_step=msg.row_step,
                      is_bigendian=msg.is_bigendian,is_dense=msg.is_dense,
                      field_layout=[dict(name=f.name,offset=f.offset,datatype=f.datatype,count=f.count) for f in msg.fields])
    elif isinstance(msg,Odometry):
        result['child_frame_id']=msg.child_frame_id
        p=msg.pose.pose.position;q=msg.pose.pose.orientation
        result.update(position=[p.x,p.y,p.z],quaternion_xyzw=[q.x,q.y,q.z,q.w])
    elif isinstance(msg,PoseStamped):
        p=msg.pose.position;q=msg.pose.orientation
        result.update(position=[p.x,p.y,p.z],quaternion_xyzw=[q.x,q.y,q.z,q.w])
    elif hasattr(msg,'point_num'):
        result.update(points=msg.point_num)
    elif isinstance(msg,TFMessage):
        result['transforms']=[dict(parent=t.header.frame_id,child=t.child_frame_id,translation=[t.transform.translation.x,t.transform.translation.y,t.transform.translation.z],quaternion_xyzw=[t.transform.rotation.x,t.transform.rotation.y,t.transform.rotation.z,t.transform.rotation.w]) for t in msg.transforms]
    if hasattr(msg,'motor_state'):
        result['joint_positions']=[float(m.q) for m in msg.motor_state[:12]]
    if hasattr(msg,'imu_state'):
        q=list(msg.imu_state.quaternion)
        result['quaternion_xyzw']=[q[1],q[2],q[3],q[0]]
        if hasattr(msg,'position'):result['position']=list(msg.position)
    return result

def timestamp_statistics(stamps):
    """Summarize header timing separately from workstation receive frequency."""
    if not stamps:return None
    deltas=[b-a for a,b in zip(stamps,stamps[1:])]
    positive=[d for d in deltas if d>0]
    return dict(samples=len(stamps),first_seconds=stamps[0],last_seconds=stamps[-1],
                duplicate_count=sum(d==0 for d in deltas),backward_count=sum(d<0 for d in deltas),
                median_period_seconds=statistics.median(positive) if positive else None,
                min_period_seconds=min(positive) if positive else None,
                max_period_seconds=max(positive) if positive else None,
                rate_from_median_period_hz=1/statistics.median(positive) if positive else None,
                note='Header intervals for received messages; missing samples can lower the apparent rate. Not a hardware exposure-rate measurement.')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path)
    parser.add_argument('--seconds',type=float,default=6,help='Receive window in seconds')
    args=parser.parse_args()
    if not math.isfinite(args.seconds) or args.seconds<=0:parser.error('--seconds must be a finite positive number')
    rclpy.init(args=[]);node=rclpy.create_node('go2_readonly_source_probe')
    subscriptions=[];records={};stamps={}
    captured_at=datetime.now(timezone.utc).isoformat()
    try:
        end=time.monotonic()+2.5
        while time.monotonic()<end:rclpy.spin_once(node,timeout_sec=.1)
        topic_map=dict(node.get_topic_names_and_types())
        topic_map.setdefault('/camera/color/image_raw',['sensor_msgs/msg/Image'])
        topic_map.setdefault('/camera/color/camera_info',['sensor_msgs/msg/CameraInfo'])
        topic_map.setdefault('/tf',['tf2_msgs/msg/TFMessage'])
        topic_map.setdefault('/tf_static',['tf2_msgs/msg/TFMessage'])
        for name,typ in {'/camera/depth/image_rect_raw':'sensor_msgs/msg/Image','/camera/depth/camera_info':'sensor_msgs/msg/CameraInfo','/camera/aligned_depth_to_color/image_raw':'sensor_msgs/msg/Image','/camera/aligned_depth_to_color/camera_info':'sensor_msgs/msg/CameraInfo','/livox/lidar':'sensor_msgs/msg/PointCloud2','/livox/imu':'sensor_msgs/msg/Imu','/utlidar/cloud_deskewed':'sensor_msgs/msg/PointCloud2','/utlidar/robot_odom':'nav_msgs/msg/Odometry','/lowstate':'unitree_go/msg/LowState','/sportmodestate':'unitree_go/msg/SportModeState'}.items():
            topic_map.setdefault(name,[typ])
        topics=list(topic_map.items())
        for name,types in sorted(topics):
            if not name.startswith(('/camera/','/miti/aligned_depth','/livox/','/utlidar/','/uslam/','/lio_sam_ros2/')) and name not in ('/icp_odom','/robot_pose','/lowstate','/sportmodestate','/tf','/tf_static'):
                continue
            if not any(t in TYPES or t.endswith(('/LowState','/SportModeState','/CustomMsg')) for t in types):
                continue
            record=dict(topic=name,types=types,publishers=node.count_publishers(name),subscribers=node.count_subscribers(name),received=0,last_message=None,sampled=False)
            records[name]=record
            stamps[name]=[]
            try:
                record['publisher_nodes']=[dict(name=i.node_name,namespace=i.node_namespace) for i in node.get_publishers_info_by_topic(name)]
            except Exception:
                record['publisher_nodes']=[]
            typ=next((TYPES[t] for t in types if t in TYPES),None)
            if typ is None:
                try:typ=get_message(types[0])
                except (ImportError,AttributeError,ValueError):pass
            if typ is None:continue
            def receive(msg,record=record):
                record['received']+=1;record['last_message']=metadata(msg)
                stamp=record['last_message'].get('stamp_seconds')
                if stamp is not None:stamps[record['topic']].append(stamp)
                if isinstance(msg,TFMessage):
                    saved=record.setdefault('transforms',{})
                    for tr in record['last_message']['transforms']:saved[tr['child']]=tr
            qos=QoSProfile(depth=50 if name.startswith('/tf') else 5,reliability=ReliabilityPolicy.RELIABLE if name=='/tf_static' else ReliabilityPolicy.BEST_EFFORT,durability=DurabilityPolicy.TRANSIENT_LOCAL if name=='/tf_static' else DurabilityPolicy.VOLATILE)
            subscriptions.append(node.create_subscription(typ,name,receive,qos))
            record['sampled']=True
        start=time.monotonic();end=start+args.seconds
        while time.monotonic()<end:rclpy.spin_once(node,timeout_sec=.1)
        elapsed=time.monotonic()-start
        for record in records.values():
            record['publishers']=node.count_publishers(record['topic'])
            record['measured_hz']=round(record['received']/elapsed,2) if record['sampled'] else None
            record['timestamp_statistics']=timestamp_statistics(stamps[record['topic']])
        result=dict(schema_version=2,captured_at_utc=captured_at,probe_host=socket.gethostname(),
                    measurement_seconds=round(elapsed,2),sources=list(records.values()))
        encoded=json.dumps(result,indent=2,default=float)
        if args.output:
            args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(encoded)
        print(encoded,flush=True)
    finally:
        node.destroy_node();rclpy.shutdown()

if __name__=='__main__':main()
