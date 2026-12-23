import copy
import numpy as np
import pytest
from go2sim.layouts import load_scene
from go2sim.separation import SeparationMonitor, segment_box_distance, validate_separation
from go2sim.world import actor_pose


@pytest.mark.parametrize('env,scene',[
    ('fusion','outdoor_campus'),('fusion','perimeter'),('fusion','building_corridor'),('fusion','building_rooms'),
    ('modeling','indoor_building'),('modeling','perimeter'),('modeling','building_corridor'),('modeling','building_rooms'),
])
def test_actor_regions_stay_separated_for_all_route_phases(env,scene):
    layout=load_scene(scene,environment=env);proof=validate_separation(layout)
    assert proof['minimum_robot_route_clearance_m']>=.30-1e-9
    assert proof['minimum_actor_clearance_m']>=.35
    # Independently sample nonmatching actor periods for many cycles, including
    # the old screenshot time, and compare every body envelope pair.
    radii=np.array([layout['separation']['actor_radius_m'][a['kind']] for a in layout['actors']])
    for t in np.r_[7.6,np.arange(0,1800,.71)]:
        positions=np.array([actor_pose(a,t)[0][:2] for a in layout['actors']])
        gaps=np.linalg.norm(positions[:,None]-positions[None,:],axis=2)-radii[:,None]-radii[None,:]
        assert gaps[np.triu_indices(len(layout['actors']),1)].min()>=.35


def test_route_crossing_and_target_overlap_are_rejected_before_startup():
    layout=load_scene('perimeter')
    bad=copy.deepcopy(layout);bad['actors'][0]['center']=[-4.,-2.8]
    with pytest.raises(ValueError,match='Go2 route'):validate_separation(bad)
    bad=copy.deepcopy(layout);bad['actors'][0]['center']=bad['actors'][3]['center']
    bad['actors'][0]['radius']=[.05,.05]
    with pytest.raises(ValueError,match='overlap or are too close'):validate_separation(bad)
    # A diagonal segment can cross a box even when both endpoints are outside.
    assert segment_box_distance(np.array([-2.,-2.]),np.array([2.,2.]),np.array([-.5,-.5]),np.array([.5,.5]))==0
    assert segment_box_distance(np.array([-2.,2.]),np.array([2.,2.]),np.array([-.5,-.5]),np.array([.5,.5]))==1.5


def test_actual_robot_drift_stops_simulation_before_overlap():
    layout=load_scene('perimeter');monitor=SeparationMonitor(layout)
    actors=np.array([actor_pose(a,0)[0] for a in layout['actors']])
    monitor.check(layout['robot_route_m'][0],actors)
    # The guard operates on actual poses, independently of the planned route.
    near_person=actors[0,:2]+[1.30,0.]
    with pytest.raises(RuntimeError,match='stopped before overlap'):monitor.check(near_person,actors)
    assert monitor.status()['minimum_robot_actor_clearance_m']>0
