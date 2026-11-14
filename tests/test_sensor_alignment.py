import copy
import numpy as np
from scipy.spatial.transform import Rotation
from go2sim.sensor_alignment import camera_mount, color_from_depth, intrinsics, select_capture
from go2sim.calibration import sensor_comparison
from go2sim.real_data import align_depth
from go2sim.world import ROOT, settings


def test_six_hz_rgb_and_ten_hz_lidar_keep_all_camera_frames_and_scan_poses():
    samples={1:[(i/6,None) for i in range(7)],3:[(i/10,None) for i in range(11)]}
    samples[6]=samples[1].copy();samples[4]=samples[1].copy()
    states=[np.array([i*.005,i*.005,0.,0.]) for i in range(201)]
    stamp=-1.;pairs=[]
    while True:
        result=select_capture(samples,states,stamp,depth_channel=6,lidar_tolerance=.055)
        if result is None:break
        stamp,rgb,matches,camera_state,lidar_state=result
        pairs.append((stamp,matches[3][0]))
        assert abs(lidar_state[1]-matches[3][0])<.005
        assert abs(camera_state[1]-stamp)<.005
    assert len(pairs)==7  # Requiring identical 6/10 Hz stamps would retain only 3.
    assert any(abs(a-b)>.03 for a,b in pairs)
    assert max(abs(a-b) for a,b in pairs)<.034
    late=copy.deepcopy(samples);late[3]=late[3][:2]
    assert select_capture(late,states,.1,6,.055) is None


def test_confirmed_relative_mounting_preserves_direction_and_internal_geometry():
    cfg=settings(ROOT/'configs/sensors_gazebo.yaml');c,l=cfg['camera'],cfg['lidar']
    Rbc=Rotation.from_euler('xyz',c['rpy_deg'],degrees=True).as_matrix()
    Rbl=Rotation.from_euler('xyz',l['rpy_deg'],degrees=True).as_matrix()
    np.testing.assert_allclose(Rbl.T@(np.array(c['position'])-l['position']),[0.,-.12,-.03],atol=1e-9)
    np.testing.assert_allclose(Rbl.T@Rbc,Rotation.from_euler('z',-1.5708).as_matrix(),atol=1e-9)
    # Moving the entire camera housing in base_link must not change its internal calibration.
    other=copy.deepcopy(c);other['position']=[3.,2.,1.];other['rpy_deg']=[12.,23.,34.]
    np.testing.assert_allclose(color_from_depth(c),color_from_depth(other),atol=1e-12)
    assert not np.allclose(camera_mount(c,'color')[0],camera_mount(c,'depth')[0])


def test_measured_raw_depth_reprojects_to_rgb_and_evidence_stays_scoped():
    cfg=settings(ROOT/'configs/sensors_gazebo.yaml');c=cfg['camera'];d=c['raw_depth']
    info=lambda v:dict(K=intrinsics(v),D=np.array(v['distortion_coefficients']),model=v['distortion_model'],width=v['width'],height=v['height'])
    aligned=align_depth(np.full((480,640),2.,np.float32),info(d),info(c),color_from_depth(c))
    assert aligned.shape==(240,424) and np.count_nonzero(aligned)>.95*aligned.size
    assert abs(np.median(aligned[aligned>0])-2.)<.05
    report=sensor_comparison(cfg,ROOT)
    by_name={r['parameter']:r for r in report['rows']}
    assert by_name['Raw depth intrinsics K']['status']=='matched_record'
    assert by_name['LiDAR to camera_link mounting']['status']=='user_confirmed_config_matched'
    assert by_name['Camera pose relative to base']['status']=='pending'
    assert by_name['Gazebo raw depth CameraInfo K']['status']=='pending'
    changed=copy.deepcopy(cfg);changed['lidar']['position'][0]+=.1
    rows=sensor_comparison(changed,ROOT)['rows']
    assert next(r for r in rows if r['parameter']=='LiDAR to camera_link mounting')['status']=='pending'


def test_web_record_does_not_claim_saved_parameters_are_active_without_runtime_evidence():
    from go2sim.sensor_manifest import sensor_manifest
    cfg=settings(ROOT/'configs/sensors_gazebo.yaml')
    s=dict(engine='Gazebo Fortress 6',sensor=dict(camera_hz=5,K=intrinsics(cfg['camera']).tolist()))
    assert not sensor_manifest(s,cfg)['runtime']['simulation_matches_saved']
    s['sensor'].update(camera_hz=6,raw_depth=dict(width=640,height=480))
    assert sensor_manifest(s,cfg)['runtime']['simulation_matches_saved']
    old=copy.deepcopy(cfg);old['lidar']['position'][0]+=.1
    assert not sensor_manifest(s,old)['runtime']['simulation_matches_saved']
