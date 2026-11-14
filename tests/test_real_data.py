from types import SimpleNamespace as NS
import json
import struct
import time
import numpy as np
import pytest
from go2sim.app import parse_args
from go2sim.real_app import load_config
from go2sim.real_data import decode_image, decode_cloud, InputBuffer, TransformGraph, align_depth
from go2sim.real_session import RealSession
from go2sim.real_recording import RealRecorder
from go2sim.real_view import PassiveView, apply_measured_state, MOTOR_ORDER
from go2sim.world import ROOT


def test_image_padding_color_order_and_big_endian_depth():
    msg=NS(width=2,height=2,encoding='bgr8',is_bigendian=False,step=8,
           data=bytes([1,2,3,4,5,6,99,99,7,8,9,10,11,12,99,99]))
    assert decode_image(msg).tolist()==[[[3,2,1],[6,5,4]],[[9,8,7],[12,11,10]]]
    msg=NS(width=2,height=2,encoding='16UC1',is_bigendian=True,step=6,
           data=struct.pack('>HHH',1000,2000,999)+struct.pack('>HHH',0,3000,999))
    np.testing.assert_allclose(decode_image(msg),[[1,2],[0,3]])
    msg.data=msg.data[:-1]
    with pytest.raises(ValueError,match='truncated'):decode_image(msg)


@pytest.mark.parametrize('big',[False,True])
def test_packed_organized_cloud_with_padding_and_nonstandard_offsets(big):
    endian='>' if big else '<'
    def point(x,y,z):return bytes([1,2])+struct.pack(endian+'fff',z,x,y)+bytes(3)
    data=point(1,2,3)+point(4,5,6)+bytes(5)+point(7,8,9)+point(float('nan'),1,2)+bytes(5)
    fields=[NS(name=n,datatype=7,count=1,offset=o) for n,o in [('z',2),('x',6),('y',10)]]
    msg=NS(width=2,height=2,fields=fields,is_bigendian=big,point_step=17,row_step=39,data=data)
    np.testing.assert_allclose(decode_cloud(msg),[[1,2,3],[4,5,6],[7,8,9]])
    msg.row_step=33
    with pytest.raises(ValueError,match='strides'):decode_cloud(msg)


def test_header_sync_rejects_different_clocks_and_stale_input():
    b=InputBuffer();b.push('depth','frame',1000,'depth',now=10)
    assert b.nearest('depth',1000.15,.2,1.5,now=10.5).value=='frame'
    assert b.nearest('depth',500,.2,1.5,now=10.5) is None
    assert b.nearest('depth',1000,.2,1.5,now=12) is None
    assert b.latest('depth',1.5,now=12) is None
    assert b.status(['depth'],1.5,now=12)['depth']['live'] is False
    frozen=b.freeze();b.push('depth','new',1001,'depth',now=12)
    assert frozen.latest('depth').value=='frame' and b.latest('depth').value=='new'


def test_transform_composition_direction_and_dynamic_time_guard():
    g=TransformGraph();g.add('lidar','camera_link',[1,0,0],[0,0,0,1]);g.add('camera_link','optical',[0,1,0],[0,0,0,1])
    np.testing.assert_allclose(g.lookup('lidar','optical')[:3,3],[1,1,0])
    np.testing.assert_allclose(g.lookup('optical','lidar')[:3,3],[-1,-1,0])
    assert g.lookup('base','optical') is None
    g.add('odom','lidar',[0,0,0],[0,0,0,1],stamp=50,received=10)
    assert g.lookup('odom','optical',50,.2,1.5,now=10.5) is not None
    assert g.lookup('odom','optical',550,.2,1.5,now=10.5) is None
    assert g.lookup('odom','optical',50,.2,1.5,now=12) is None


def info(w,h,f=1):
    return dict(width=w,height=h,K=np.array([[f,0,0],[0,f,0],[0,0,1.]]),D=np.zeros(5),model='plumb_bob')


def test_depth_alignment_uses_extrinsics_and_nearest_z_occlusion():
    d=np.array([[1,2]],np.float32);T=np.eye(4);T[0,3]=1
    # depth u=0,z=1 and u=1,z=2 both project to pixel 1 after +1m translation.
    out=align_depth(d,info(2,1),info(4,1,f=.6),T)
    assert out.shape==(1,4) and out[0,1]==1 and np.count_nonzero(out)==1
    with pytest.raises(ValueError,match='size'):align_depth(d,info(3,1),info(4,1),T)


def prepared_session():
    cfg=load_config(ROOT/'configs/real_go2.yaml');cfg['detector']['kind']='none'
    profile=parse_args(['--source','real','--environment','modeling']).profile
    source=NS(buffer=InputBuffer(),transforms=TransformGraph(),failure=None)
    b=source.buffer; now=time.monotonic()
    color=np.full((4,8,3),80,np.uint8);depth=np.full((4,8),2,np.float32)
    b.push('rgb',color,1000,'color',now);b.push('color_info',info(8,4,10),1000,'color',now)
    b.push('depth',depth,1000.1,'depth',now);b.push('depth_info',info(8,4,10),1000.1,'depth',now)
    b.push('lidar',np.array([[2,0,1.]],np.float32),1000,'livox_frame',now)
    pose=dict(position=[0,0,.1],quaternion_xyzw=[0,0,0,1],child_frame='base_link')
    b.push('odom',pose,500,'odom',now);b.push('map_cloud',np.array([[2,1,.5]],np.float32),500,'odom',now)
    source.transforms.add('color','depth',[0,0,0],[0,0,0,1])
    return RealSession(source,cfg,profile,render=False),source,cfg,profile


def test_real_session_keeps_local_alignment_but_blocks_uncalibrated_fusion():
    session,source,_,_=prepared_session()
    state,images,arrays=session.snapshot()
    assert state['source']=='real' and state['readiness']['depth_aligned']
    assert arrays['aligned_depth'].shape==(4,8) and 'fusion' in images
    assert not state['readiness']['fusion_ready'] and not state['readiness']['world_tracking']
    assert state['sync']['lidar_odom_delta']==500 and state['fused']==0 and state['tracks']==[]
    assert state['readiness']['map_cloud'] and state['map']['frame']=='odom' and state['map']['voxel_count']==1
    assert any('时间戳' in w for w in state['warnings'])
    session.reset();assert len(session.cloud.voxels)==0


def test_stale_real_input_never_reuses_images_or_arrays():
    session,source,cfg,_=prepared_session();session.snapshot()
    cfg['freshness_seconds']=.000001
    time.sleep(.002)
    state,images,arrays=session.snapshot()
    assert state['status']=='waiting' and not state['readiness']['rgb'] and not state['readiness']['pose']
    assert 'rgb' not in images and 'fusion' not in images and 'depth' not in images
    assert arrays['rgb'] is None and arrays['lidar'] is None and arrays['aligned_depth'] is None
    assert state['observations']==[] and state['tracks']==[]


def test_real_model_maps_unitree_motor_order_without_actuators_or_physics():
    view=PassiveView()
    try:
        assert view.model.nu==0
        q=np.arange(12)*.01;pose=dict(position=[1,2,.06],quaternion_xyzw=[0,0,.6,.8])
        apply_measured_state(view.model,view.data,pose,q)
        np.testing.assert_allclose(view.data.qpos[:7],[1,2,.06,.8,0,0,.6])
        for name,value in zip(MOTOR_ORDER,q):assert view.data.qpos[view.model.jnt_qposadr[view.model.joint(name).id]]==value
        assert view.data.time==0 and np.all(view.data.qvel==0)
    finally:view.close()


def test_real_mode_ports_recording_and_simulation_output_are_separate(tmp_path):
    a=parse_args(['--source','real','--environment','fusion']);b=parse_args(['--source','real','--environment','modeling'])
    assert (a.port,b.port)==(8991,8992) and a.profile['output_root']!=b.profile['output_root']
    with pytest.raises(SystemExit):parse_args(['--source','real','--ros'])
    with pytest.raises(SystemExit):parse_args(['--source','real','--scene','hall'])
    session,_,cfg,profile=prepared_session();state,images,arrays=session.snapshot()
    recorder=RealRecorder(profile,cfg,tmp_path/'recording')
    recorder.write(state,images,arrays);path=recorder.close()
    assert json.loads((path/'metadata.json').read_text())['source']=='real'
    saved=np.load(next((path/'snapshots').glob('*.npz')))
    assert saved['rgb_stamp']==1000 and saved['aligned_depth_stamp']==1000.1
    assert 'color_from_depth' in saved and 'color_from_lidar' not in saved
    assert not (path/'scene_reference.json').exists()


def test_dual_real_sessions_share_inputs_but_keep_estimates_separate():
    first,source,cfg,_=prepared_session()
    second=RealSession(source,cfg,parse_args(['--source','real','--environment','fusion']).profile,render=False)
    buffer=source.buffer.freeze();a,_,_=first.snapshot(buffer=buffer);b,_,_=second.snapshot(buffer=buffer)
    assert a['streams']['rgb']['received']==b['streams']['rgb']['received']
    assert first.cloud is not second.cloud and first.tracker is not second.tracker
    second.reset()
    assert len(first.cloud.voxels)==1 and len(second.cloud.voxels)==0 and first.trail
    assert parse_args(['--source','real','--real-dual']).real_dual
    with pytest.raises(SystemExit):parse_args(['--source','real','--real-dual','--port','8993'])
