import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment
from go2sim.simulation import Simulation
from go2sim.world import actor_specs, actor_pose

@pytest.mark.parametrize('scene',['corridor','warehouse','hall'])
def test_scene_has_five_moving_targets_and_sensor_derived_tracks(scene):
    sim=Simulation(scene)
    try:
        for _ in range(5):
            frame,state,_=sim.tick()
        assert sim.model.nu==12 and sim.model.nmocap==5
        assert len(state['tracks'])==5
        assert state['fused']==5
        assert len(frame.points)>1000
        assert frame.rgb.shape==(360,640,3)
        assert np.isfinite(frame.depth).all()
        tracks=state['tracks'];truth=state['evaluation_truth']
        cost=np.array([[np.linalg.norm(np.array(tr['position'])-gt['position'][:2]) if tr['kind']==gt['kind'] else 1e6 for gt in truth] for tr in tracks])
        rows,cols=linear_sum_assignment(cost)
        assert cost[rows,cols].max()<.65  # Surface centroid differs from object centre.
        for spec in actor_specs():
            assert np.linalg.norm(actor_pose(spec,0)[0]-actor_pose(spec,1)[0])>.05
        assert sim.mapping.observed.sum()>100
    finally:
        sim.close()
