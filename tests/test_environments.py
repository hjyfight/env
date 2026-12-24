import json
import numpy as np
import pytest
from go2sim.app import parse_args
from go2sim.environments import load_environment
from go2sim.modeling import SceneHistory
from go2sim.simulation import Simulation
from go2sim.recording import Recorder

def test_named_environments_have_distinct_identity_and_reject_module_override():
    a=parse_args(['--environment','fusion']);b=parse_args(['--environment','modeling'])
    assert (a.port,b.port)==(8891,8892)
    assert (a.module,b.module)==('fusion','mapping')
    assert a.profile['output_root']!=b.profile['output_root']
    assert a.profile['ros_domain_id']!=b.profile['ros_domain_id']
    assert a.config==b.config  # Same intended physical sensor arrangement.
    with pytest.raises(SystemExit):parse_args(['--environment','fusion','--module','mapping'])

def test_scene_history_reports_measured_motion_and_cleared_occupancy():
    history=SceneHistory((3,3));grid=np.full((3,3),-1,np.int8);grid[1,1]=90
    track=dict(id=7,kind='cart',position=[1.,2.],observed=True)
    first=history.update(grid,[track],0)
    assert first['new_occupied_cells']==1 and history.last_changes['events'][0]['event']=='appeared'
    grid[1,1]=55
    assert history.update(grid,[track],.5)['cleared_cells']==0
    grid[1,1]=10;track['position']=[1.3,2.]
    second=history.update(grid,[track],1)
    assert second['cleared_cells']==1 and history.last_changes['events'][0]['event']=='moved'
    history.update(grid,[],4)
    assert history.last_changes['events'][0]['event']=='lost'

@pytest.mark.parametrize('name',['fusion','modeling'])
@pytest.mark.parametrize('scene',['corridor','warehouse','hall'])
def test_each_environment_records_its_own_outputs_in_all_scenes(tmp_path,name,scene):
    profile=load_environment(name)
    sim=Simulation(scene,profile['module'],environment=profile)
    recorder=None
    try:
        recorder=Recorder(sim,tmp_path/name)
        for _ in range(5):
            frame,state,images=sim.tick();recorder.write(frame,state,images,sim)
        output=recorder.close(sim);recorder=None
        assert state['environment']['id']==name
        assert state['fused']==5 and (state['tracks']==[] if name=='fusion' else len(state['tracks'])==5)
        for filename in profile['required_artifacts']:
            assert (output/filename).is_file(),filename
        if name=='fusion':
            assert state['changes'] is None and state['map']['observed_cells']==0
            assert not (output/'occupancy.npy').exists()
            observations=json.loads((output/'fusion_results.jsonl').read_text().splitlines()[-1])['observations']
            assert len(observations)==5 and all(o['source']=='rgbd+lidar' for o in observations)
        else:
            assert state['map']['observed_cells']>100 and state['changes']['total_events']>=5
            assert not (output/'fusion_results.jsonl').exists()
            reference=json.loads((output/'scene_reference.json').read_text())
            assert {o['role'] for o in reference['objects']}=={o['role'] for o in sim.layout['geometries']}
    finally:
        if recorder:recorder.close(sim,error='test interrupted')
        sim.close()
