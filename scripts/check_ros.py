"""Receive actual DDS messages from a short-lived simulator and check interfaces."""
from pathlib import Path
import json
import argparse
import subprocess
import time
import rclpy
from sensor_msgs.msg import Image, CameraInfo, PointCloud2, JointState
from nav_msgs.msg import Odometry, OccupancyGrid
from rosgraph_msgs.msg import Clock
from std_msgs.msg import String
from tf2_msgs.msg import TFMessage
from rclpy.qos import QoSProfile, DurabilityPolicy

ROOT=Path(__file__).resolve().parents[1]

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=ROOT/'outputs/gazebo_ros_interface_check.json')
    args=parser.parse_args()
    rclpy.init();node=rclpy.create_node('go2_sim_interface_check')
    received={};subs=[]
    for topic,typ in [('/camera/color/image_raw',Image),('/camera/aligned_depth_to_color/image_raw',Image),('/camera/color/camera_info',CameraInfo),('/camera/depth/image_rect_raw',Image),('/camera/depth/camera_info',CameraInfo),('/livox/lidar',PointCloud2),('/joint_states',JointState),('/odom',Odometry),('/clock',Clock),('/sim/tracks',String),('/map',OccupancyGrid),('/tf',TFMessage),('/tf_static',TFMessage)]:
        qos=QoSProfile(depth=10,durability=DurabilityPolicy.TRANSIENT_LOCAL) if topic in ['/map','/tf_static'] else 10
        subs.append(node.create_subscription(typ,topic,lambda msg,t=topic:received.__setitem__(t,msg),qos))
    p=subprocess.Popen(['bash','run_demo.sh','--ros','--no-server','--duration','4','--fast'],cwd=ROOT)
    try:
        deadline=time.monotonic()+50
        while time.monotonic()<deadline and (p.poll() is None or len(received)<13):
            rclpy.spin_once(node,timeout_sec=.1)
            if p.poll() is not None:
                break
        assert p.wait(timeout=5)==0
        assert len(received)==13, f'Missing topics: received {list(received)}'
        rgb=received['/camera/color/image_raw'];depth=received['/camera/aligned_depth_to_color/image_raw']
        assert rgb.encoding=='rgb8' and (rgb.height,rgb.width)==(240,424) and len(rgb.data)==424*240*3
        assert depth.encoding=='32FC1' and len(depth.data)==424*240*4
        raw=received['/camera/depth/image_rect_raw'];raw_info=received['/camera/depth/camera_info']
        assert raw.encoding=='16UC1' and (raw.height,raw.width)==(480,640) and len(raw.data)==640*480*2
        assert raw.header.frame_id==raw_info.header.frame_id=='camera_depth_optical_frame'
        assert abs(raw_info.k[0]-391.4443054199219)<1e-5
        cloud=received['/livox/lidar']
        assert cloud.width>500 and len(cloud.data)==cloud.width*12 and cloud.header.frame_id=='livox_frame'
        assert len(received['/joint_states'].position)==12
        grid=received['/map'];assert len(grid.data)==grid.info.width*grid.info.height
        assert len(json.loads(received['/sim/tracks'].data)['tracks'])>0
        frames={t.child_frame_id for t in received['/tf_static'].transforms}
        assert {'camera_link','camera_color_optical_frame','livox_frame'} <= frames
        assert {'camera_depth_frame','camera_depth_optical_frame','camera_color_frame'}<=frames
        assert len(frames)==len(received['/tf_static'].transforms)
        stamp=lambda h:h.stamp.sec+h.stamp.nanosec/1e9
        delta=abs(stamp(rgb.header)-stamp(cloud.header));assert delta<=.055
        out=dict(status='passed',topics=sorted(received),rgb_shape=[rgb.height,rgb.width],depth_encoding=depth.encoding,
                 raw_depth_shape=[raw.height,raw.width],raw_depth_encoding=raw.encoding,raw_depth_K=list(raw_info.k),
                 lidar_camera_stamp_difference_seconds=delta,lidar_points=cloud.width,clock_seconds=received['/clock'].clock.sec)
        (ROOT/'outputs').mkdir(exist_ok=True)
        args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(out,indent=2))
        print(json.dumps(out,indent=2))
    finally:
        if p.poll() is None:
            p.terminate();p.wait(timeout=10)
        node.destroy_node();rclpy.shutdown()

if __name__=='__main__':
    main()
