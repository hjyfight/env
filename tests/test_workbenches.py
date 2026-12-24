"""Integration checks for six distinct profiles, exclusive controls and honest evaluation."""
from http.server import ThreadingHTTPServer
import json
import threading
import urllib.request
import urllib.error

import numpy as np
import pytest
from go2sim.core.server import Shared, make_handler
from go2sim.core.environments import load_environment
from go2sim.core.layouts import load_scene
from go2sim.core.sensors import SensorFrame
from go2sim.core.simulation import Simulation
from go2sim.core.recording import Recorder
from go2sim.core.observations import Detection
from go2sim.fusion_env.degradation import DegradationInjector
from go2sim.fusion_env.evaluator import FusionEvaluator
from go2sim.fusion_env.pipeline import FusionPipeline
from go2sim.modeling_env.evaluator import ModelingEvaluator
from go2sim.modeling_env.mapping import DualOccupancyMapper
from go2sim.modeling_env.modeling import SceneHistory

ENV_SCENES = {
    'fusion': ['outdoor_perimeter', 'outdoor_corridor', 'outdoor_courtyard'],
    'modeling': ['indoor_lobby', 'indoor_corridor', 'indoor_rooms'],
}


def test_six_profiles_have_distinct_geometry_routes_and_workloads():
    profiles = [load_scene(scene, environment=env) for env, scenes in ENV_SCENES.items() for scene in scenes]
    assert len({d['id'] for d in profiles}) == 6
    assert len({d['name'] for d in profiles}) == 6
    assert len({d['sha256'] for d in profiles}) == 6
    assert len({json.dumps(d['geometries'], sort_keys=True) for d in profiles}) == 6
    assert len({json.dumps(d['robot_route_m']) for d in profiles}) == 6
    for d in profiles:
        assert len(d['actors']) >= 5
        assert {a['kind'] for a in d['actors']} == {'person', 'cart'}
        assert d['separation_check']['minimum_robot_route_clearance_m'] >= .2999
        if d['scenario_profile']['environment'] == 'fusion':
            assert not d.get('movable_obstacles')
            assert {a.get('style') for a in d['actors']} == {'outdoor_visitor', 'outdoor_ugv'}
        else:
            assert {a.get('style') for a in d['actors']} == {'indoor_staff', 'indoor_trolley'}
            assert d['movable_obstacles'][0]['states'][1]['start_s'] == 25
            assert len(d['movable_obstacles'][0]['states']) == 3


@pytest.mark.parametrize('env', ['fusion', 'modeling'])
def test_exclusive_http_pages_controls_and_assets(env):
    shared = Shared(load_environment(env))
    server = ThreadingHTTPServer(('127.0.0.1', 0), make_handler(shared))
    worker = threading.Thread(target=server.serve_forever, daemon=True); worker.start()
    url = f'http://127.0.0.1:{server.server_port}'
    def post(payload):
        req = urllib.request.Request(url+'/api/control', data=json.dumps(payload).encode(),
                                     headers={'Content-Type':'application/json'}, method='POST')
        return urllib.request.urlopen(req)
    try:
        html = urllib.request.urlopen(url).read().decode()
        assert f'src="/{env}.js"' in html and 'window.GO2_ENV = {' in html
        assert ('id="layerMap"' in html) == (env == 'modeling')
        assert ('id="fusion_compare"' in html) == (env == 'fusion')
        assert ('id="overview"' in html)
        assert 'id="zoneBar"' in html
        assert ('href="/sensors"' in html) == (env == 'fusion')
        if env == 'fusion':
            assert urllib.request.urlopen(url + '/sensors').status == 200
            sensors_html = urllib.request.urlopen(url + '/sensors').read().decode()
            assert '设备型号' not in sensors_html and '雷达扫描与点字段' not in sensors_html
            assert '确认跟踪' not in urllib.request.urlopen(url + '/fusion.js').read().decode()
        else:
            with pytest.raises(urllib.error.HTTPError) as failure:
                urllib.request.urlopen(url + '/sensors')
            assert failure.value.code == 404
        for asset in ['/workbench.js','/workbench.css',f'/{env}.js']:
            assert urllib.request.urlopen(url+asset).status == 200
        own = {'action':'fusion_config','perception_mode':'rgb_only','degradations':{'low_light':True}} if env == 'fusion' else {'action':'relocate_obstacle'}
        assert post(own).status == 202
        other = {'action':'relocate_obstacle'} if env == 'fusion' else {'action':'fusion_config','perception_mode':'fusion'}
        with pytest.raises(urllib.error.HTTPError) as failure:post(other)
        assert failure.value.code == 409
        with pytest.raises(urllib.error.HTTPError) as failure:post({'action':'fusion_config','degradations':{'low_light':'false'}})
        assert failure.value.code == 400
    finally:
        server.shutdown(); server.server_close(); worker.join()


def frame():
    return SensorFrame(time=1.,rgb=np.full((32,32,3),200,np.uint8),depth=np.ones((32,32),np.float32),
                       points=np.array([[0.,0.,1.]]),K=np.array([[20.,0.,16.],[0.,20.,16.],[0.,0.,1.]]),
                       camera_origin=np.zeros(3),camera_rotation=np.eye(3),lidar_origin=np.zeros(3),lidar_rotation=np.eye(3))


def det(position, source):
    return Detection('person',[10,10,10,10],np.ones((32,32),bool),np.array(position,float),source=source)


def test_fusion_baseline_uses_same_frame_even_in_rgb_mode_and_keeps_misses():
    e = FusionEvaluator();cfg=DegradationInjector().config.as_dict();cfg['perception_mode']='rgb_only'
    truth=[dict(name='p',kind='person',position=[0.,0.,1.])]
    modes={'rgb_only':[det([1.,0.,1.],'rgb_only')],'fusion':[det([.1,0.,1.],'rgbd+lidar')]}
    first=e.evaluate(frame(),modes['rgb_only'],[],truth,cfg,modes)
    assert first['frame_fusion_error_m']==.1 and first['active_mode_error_m']==1.
    assert first['error_reduction_vs_single_pct']==90.
    assert first['comparison_rows'][0]['fused_xy']==[.1,0.]
    cfg['degradations']['low_light']=True
    second=e.evaluate(frame(),[],[],truth,cfg,{'rgb_only':[],'fusion':modes['fusion']})
    assert second['error_reduction_vs_single_pct'] is None
    assert second['comparison_rows'][0]['rgb_mono_xy'] is None
    assert second['frame_mode_stats']['rgb_only']['missed_in_fov']==1
    assert second['frame_fusion_error_m']==.1


def test_degradation_changes_measurements_without_mutating_raw_frame():
    f=frame();injector=DegradationInjector({'degradations':{'low_light':True,'depth_noise':True,'lidar_sparse':True}})
    changed,_=injector.apply(f);again,_=injector.apply(f)
    assert np.array_equal(f.rgb,np.full_like(f.rgb,200))
    assert changed.rgb.mean()<f.rgb.mean()/2
    assert np.array_equal(changed.rgb,again.rgb)
    assert np.count_nonzero(changed.depth==0)>0
    assert not np.array_equal(changed.points,f.points)
    with pytest.raises(ValueError):injector.update({'degradations':{'low_light':'false'}})


def test_fusion_before_after_comparison_and_outdoor_zones():
    layout = load_scene('outdoor_campus', environment='fusion')
    pipe = FusionPipeline(scenario_profile=layout['scenario_profile'])
    zones_xy = [(-10.0, -7.2), (13.6, 1.0), (6.0, 3.2)]
    for i, (cx, cy) in enumerate(zones_xy):
        f = SensorFrame(
            time=float(i + 1),
            rgb=np.full((60, 80, 3), 180, np.uint8),
            depth=np.full((60, 80), 4.0, np.float32),
            points=np.array([[cx, cy + 3.0, 1.1], [cx + .1, cy + 3.0, 1.3], [cx - .1, cy + 3.0, 1.5]]),
            K=np.array([[60., 0., 40.], [0., 60., 30.], [0., 0., 1.]]),
            camera_origin=np.array([cx, cy, 0.5]),
            camera_rotation=np.eye(3),
            lidar_origin=np.array([cx, cy, 0.5]),
            lidar_rotation=np.eye(3),
        )
        truth = [dict(name='p1', kind='person', position=[cx, cy + 3.0, 0.0])]
        _, _, _, summary, images = pipe.process(f, np.zeros((60, 80, 3), np.uint8), truth)
        assert 'fusion_compare' in images and images['fusion_compare'].ndim == 3
        assert summary['active_zone']['index'] == i + 1
        assert not any(summary['config']['degradations'].values())
    report = pipe.export_evaluation('outdoor_campus', {'camera': {'width': 424, 'height': 240}, 'lidar': {}})
    assert set(report['by_zone']) == {'zone_1_perimeter', 'zone_2_corridor', 'zone_3_rooms'}


def test_ghost_comparison_changes_only_dynamic_masking():
    m=DualOccupancyMapper({'bounds':[-5,5,-5,5],'resolution':.1})
    points=np.array([[3,0,.8],[1,1,.8]],float);origin=np.array([0,0,.5])
    for _ in range(6):m.update(points,origin,[],.1)
    assert np.array_equal(m.static_map.grid,m.unfiltered_map.grid)
    m=DualOccupancyMapper({'bounds':[-5,5,-5,5],'resolution':.1})
    for _ in range(6):m.update(points,origin,[dict(kind='person',position=[1.,1.])],.1)
    col,row=m.static_map.cells(points)[1]
    assert m.static_map.occupancy()[row,col]<50 and m.unfiltered_map.occupancy()[row,col]>80


def test_relocation_requires_sensor_evidence_and_counts_transition_once():
    layout=dict(geometries=[],actors=[],scenario_profile={})
    cfg={'bounds':[-5,5,-5,5],'resolution':.1};m=DualOccupancyMapper(cfg);e=ModelingEvaluator(layout,cfg)
    h=SceneHistory(m.static_map.grid.shape,bounds=cfg['bounds'],resolution=.1)
    mob=dict(name='box',label='箱体',size_m=[.25,.25,.5],position_m=[1.,0.,.5],yaw_deg=0,
             active_state_index=0,states_count=2,active_zone='原位置',previous_xy=[3.,0.])
    a,_=e.evaluate(m,[],[mob],None);h.update(m.static_map.occupancy(),[],0,a['movable_obstacles'])
    mob.update(position_m=[3.,0.,.5],active_state_index=1,active_zone='新位置')
    a,_=e.evaluate(m,[],[mob],None);h.update(m.static_map.occupancy(),[],1,a['movable_obstacles'])
    assert e.relocation_detected_total==0
    assert [event['event'] for event in h.last_changes['events']]==['obstacle_scheduled']
    m.static_map.grid[50,80]=3;m.static_map.observed[50,80]=True
    a,_=e.evaluate(m,[],[mob],None);h.update(m.static_map.occupancy(),[],2,a['movable_obstacles'])
    assert e.relocation_detected_total==1
    assert any(ev['event']=='obstacle_relocated' for ev in h.last_changes['events'])
    for t in range(3,6):
        a,_=e.evaluate(m,[],[mob],None);h.update(m.static_map.occupancy(),[],t,a['movable_obstacles'])
    assert e.relocation_detected_total==1 and not h.last_changes['events']


@pytest.mark.parametrize('env,scene', [(e, s) for e, scs in ENV_SCENES.items() for s in scs])
def test_six_runtime_pipelines_record_evaluations(tmp_path, env, scene):
    profile=load_environment(env);sim=Simulation(scene,profile['module'],environment=profile);rec=None
    try:
        rec=Recorder(sim,tmp_path/env)
        for _ in range(4):
            f,s,images=sim.tick();rec.write(f,s,images,sim)
        output=rec.close(sim);rec=None
        assert s['scenario_profile']['environment']==env
        for artifact in profile['required_artifacts']:assert (output/artifact).is_file(),artifact
        report=json.loads((output/f'{env}_evaluation.json').read_text())
        assert report['environment']==env
        if env=='fusion':
            assert s['modeling_eval'] is None and s['map']['observed_cells']==0
            assert s['tracks'] == []
            assert (output / 'sensor_comparison.json').is_file()
            comp = json.loads((output / 'sensor_comparison.json').read_text())
            assert comp['rows'] and all(
                r['status'].startswith('matched') or r['status'] in ('runtime_verified', 'user_confirmed_config_matched')
                for r in comp['rows']
            )
            assert set(report['by_mode'])=={'fusion','rgb_only','depth_only','lidar_only'}
            sim.configure_fusion({'perception_mode':'rgb_only','degradations':{'low_light':True}})
            _,dark,_=sim.tick();st=dark['fusion_eval']['frame_mode_stats']
            assert st['fusion']['matched_in_fov']>st['rgb_only']['matched_in_fov']
        else:
            assert s['fusion_eval'] is None and s['map']['observed_cells']>0
            assert not (output / 'sensor_comparison.json').exists()
            assert report['layers']['occupancy_runs']
            assert report['movable_obstacles'] and 'rgb' not in images
            sim.trigger_movable_shift();_,shifted,_=sim.tick()
            assert shifted['movable_obstacles'][0]['active_state_index']==1
        json.dumps(s,allow_nan=False)
    finally:
        if rec:rec.close(sim,error='test interrupted')
        sim.close()


def test_fusion_rejects_tree_trunk_under_canopy_in_daylight_and_dark():
    from go2sim.fusion_env.perception import perceive_by_mode
    # Synthetic tree: trunk cylinder at x=0, y=4.0, z=0.3..1.8 + canopy overhang at y=3.3..4.0, z=2.0..2.5
    rng = np.random.default_rng(7)
    trunk_z = np.linspace(0.3, 1.8, 25)
    trunk = np.column_stack([rng.uniform(-0.14, 0.14, 25), np.full(25, 4.0) + rng.uniform(-0.12, 0.12, 25), trunk_z])
    canopy = np.column_stack([rng.uniform(-0.5, 0.5, 20), np.full(20, 3.35) + rng.uniform(-0.1, 0.1, 20), rng.uniform(2.0, 2.45, 20)])
    pts = np.vstack([trunk, canopy])
    # Bright brown trunk on gray wall (no blue/orange actor pixels)
    rgb = np.full((240, 424, 3), 185, np.uint8)
    rgb[40:200, 190:230] = [122, 99, 76]
    rgb[0:60, 140:280] = [56, 158, 66]
    depth = np.full((240, 424), 8.0, np.float32)
    depth[40:200, 190:230] = 4.0
    depth[0:60, 140:280] = 3.35
    K = np.array([[305.0, 0.0, 212.0], [0.0, 305.0, 120.0], [0.0, 0.0, 1.0]])
    R = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])  # camera looking along +Y
    f = SensorFrame(time=1.0, rgb=rgb, depth=depth, points=pts, K=K,
                    camera_origin=np.array([0., 0., 0.5]), camera_rotation=R,
                    lidar_origin=np.array([0., 0., 0.5]), lidar_rotation=R)
    assert perceive_by_mode(f, mode='fusion', degradations={}) == []
    assert perceive_by_mode(f, mode='fusion', degradations={'low_light': True}) == []
    assert perceive_by_mode(f, mode='lidar_only', degradations={}) == []
