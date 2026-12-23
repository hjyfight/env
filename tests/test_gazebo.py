import copy
import json
import xml.etree.ElementTree as ET
import numpy as np
import pytest
from go2sim.app import parse_args
from go2sim.calibration import sensor_comparison
from go2sim.gazebo_world import generate_world
from go2sim.layouts import load_scene
from go2sim.world import ROOT, settings


@pytest.mark.parametrize('env,scene',[('fusion','outdoor_campus'),('modeling','indoor_building'),('fusion','perimeter'),('fusion','building_corridor'),('fusion','building_rooms')])
def test_native_world_preserves_robot_and_sensor_calibration(tmp_path,env,scene):
    cfg=settings(ROOT/'configs/sensors_gazebo.yaml')
    path=generate_world(load_scene(scene,environment=env),cfg,tmp_path,'/tmp/control.sock','/tmp/sensors.sock',ROOT/'gazebo/build/libgo2_twin.so')
    world=ET.parse(path).getroot().find('world')
    robot=world.find("model[@name='go2']")
    assert len(robot.findall('joint'))==12
    for link in robot.findall('link'):
        assert float(link.findtext('inertial/mass'))>0
        i=link.find('inertial/inertia')
        matrix=np.array([[float(i.findtext(k)) for k in row] for row in [('ixx','ixy','ixz'),('ixy','iyy','iyz'),('ixz','iyz','izz')]])
        assert (np.linalg.eigvalsh(matrix)>0).all()
    camera=robot.find("link[@name='base']/sensor[@name='d435i']")
    assert camera.get('type')=='rgbd_camera'
    assert int(camera.findtext('camera/image/width'))==424
    assert float(camera.findtext('update_rate'))==6
    depth=robot.find("link[@name='base']/sensor[@name='d435i_depth']")
    assert int(depth.findtext('camera/image/width'))==640
    assert int(depth.findtext('camera/image/height'))==480
    for key,value in cfg['camera']['raw_depth']['intrinsics'].items():
        assert float(depth.findtext('camera/lens/intrinsics/'+key))==value
    for key,value in cfg['camera']['intrinsics'].items():
        assert float(camera.findtext('camera/lens/intrinsics/'+key))==value
    assert len(ET.parse(tmp_path/'robot/go2.urdf').getroot().findall('joint'))==12
    actors=world.find("plugin[@name='go2::TwinSystem']").findall('actor')
    assert len(actors)>=5 and all(world.find(f"model[@name='{a.get('name')}']") is not None for a in actors)


def test_measurement_evidence_required_and_unknown_values_stay_pending(tmp_path):
    layout=json.loads((ROOT/'configs/scenes/perimeter.json').read_text())
    layout['provenance'].update(status='measured',site='test site',evidence=['missing.jpg'])
    (tmp_path/'perimeter.json').write_text(json.dumps(layout))
    with pytest.raises(ValueError,match='Missing scene measurement evidence'):load_scene('perimeter',tmp_path)
    cfg=settings(ROOT/'configs/sensors_gazebo.yaml')
    report=sensor_comparison(cfg,ROOT)
    assert report['overall']=='partial_not_calibrated'
    assert next(r for r in report['rows'] if r['parameter']=='RGB intrinsics K')['status']=='matched_record'
    assert next(r for r in report['rows'] if r['parameter']=='Gazebo CameraInfo K')['status']=='pending'
    modified=copy.deepcopy(cfg);modified['camera']['intrinsics']['fx']+=3
    report=sensor_comparison(modified,ROOT)
    assert next(r for r in report['rows'] if r['parameter']=='RGB intrinsics K')['status']=='pending'


def test_default_engine_and_explicit_legacy_config():
    args=parse_args(['--environment','fusion'])
    assert args.engine=='gazebo' and args.scene=='outdoor_campus'
    assert args.config.name=='sensors_gazebo.yaml'
    args=parse_args(['--environment','fusion','--engine','mujoco'])
    assert args.engine=='mujoco' and args.config.name=='sensors.yaml'
