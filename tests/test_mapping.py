import numpy as np
from go2sim.mapping import OccupancyMap

def test_observed_wall_and_tracked_dynamic_object_are_separated():
    m=OccupancyMap(dict(bounds=[-5,5,-5,5],resolution=.1))
    points=np.array([[3,0,.8],[1,1,.8]],float)
    tracks=[dict(kind='person',position=[1.,1.])]
    for _ in range(5):m.update(points,np.array([0,0,.5]),tracks,.1)
    wall,person=m.cells(points)
    assert m.occupancy()[wall[1],wall[0]]>80
    assert m.occupancy()[person[1],person[0]]<50
    assert m.occupancy()[0,0]==-1

def test_vacated_obstacle_is_cleared_by_new_free_space_evidence():
    m=OccupancyMap(dict(bounds=[-5,5,-5,5],resolution=.1))
    origin=np.array([0,0,.5]);old=np.array([[1.,0.,.5]])
    for _ in range(5):m.update(old,origin,[],.1)
    old_cell=m.cells(old)[0]
    assert m.grid[old_cell[1],old_cell[0]]>1
    for _ in range(20):m.update(np.array([[3,0,.5]]),origin,[],.1)
    assert m.grid[old_cell[1],old_cell[0]]<0
