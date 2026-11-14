"""Scenario traffic separation, independent of perception and hardware control."""
import itertools
import numpy as np


def point_segment_distance(p, a, b):
    delta=b-a
    t=np.clip(np.dot(p-a,delta)/np.dot(delta,delta),0.,1.)
    return float(np.linalg.norm(p-a-t*delta))


def segment_box_distance(a, b, lo, hi):
    # Slab intersection includes endpoints and boundary tangencies.
    begin,end=0.,1.
    for i in range(2):
        if abs(b[i]-a[i])<1e-12:
            if a[i]<lo[i] or a[i]>hi[i]:break
        else:
            t1,t2=sorted(((lo[i]-a[i])/(b[i]-a[i]),(hi[i]-a[i])/(b[i]-a[i])))
            begin=max(begin,t1);end=min(end,t2)
            if begin>end:break
    else:
        if begin<=end:return 0.
    corners=[np.array([x,y]) for x in (lo[0],hi[0]) for y in (lo[1],hi[1])]
    distances=[point_segment_distance(p,a,b) for p in corners]
    distances.extend(float(np.linalg.norm(p-np.clip(p,lo,hi))) for p in (a,b))
    return min(distances)


def actor_bounds(actor):
    if 'waypoints_m' in actor:
        points=np.asarray(actor['waypoints_m'],float)
        return points.min(axis=0),points.max(axis=0)
    center=np.asarray(actor['center'],float);radius=np.asarray(actor['radius'],float)
    return center-radius,center+radius


def validate_separation(layout):
    """Conservative all-phase bound, not a sample of selected start times."""
    config=layout.get('separation')
    if not config:return None
    keys=('robot_radius_m','robot_tracking_allowance_m','route_clearance_m','actor_clearance_m','stop_clearance_m')
    values=np.asarray([config[k] for k in keys]+[config['actor_radius_m'][k] for k in ('person','cart')],float)
    if not np.isfinite(values).all() or np.any(values<=0):raise ValueError('Separation distances must be finite and positive')
    if config['stop_clearance_m']>=min(config['route_clearance_m'],config['actor_clearance_m']):
        raise ValueError('Runtime stop clearance must be smaller than planned separation')
    actors=layout['actors'];route=np.asarray(layout['robot_route_m'],float)
    bounds=[actor_bounds(a) for a in actors];radii=[config['actor_radius_m'][a['kind']] for a in actors]
    robot=[];pairs=[]
    for i,actor in enumerate(actors):
        distance=min(segment_box_distance(a,b,*bounds[i]) for a,b in zip(route,np.roll(route,-1,axis=0)))
        clearance=distance-radii[i]-config['robot_radius_m']-config['robot_tracking_allowance_m']
        robot.append(dict(actor=actor['name'],clearance_m=clearance))
        if clearance+1e-9<config['route_clearance_m']:
            raise ValueError(f"{actor['name']} activity envelope is too close to the Go2 route: {clearance:.3f} m")
    for i,j in itertools.combinations(range(len(actors)),2):
        alo,ahi=bounds[i];blo,bhi=bounds[j]
        distance=np.linalg.norm(np.maximum(0,np.maximum(alo-bhi,blo-ahi)))
        clearance=float(distance-radii[i]-radii[j])
        pairs.append(dict(actors=[actors[i]['name'],actors[j]['name']],clearance_m=clearance))
        if clearance+1e-9<config['actor_clearance_m']:
            raise ValueError(f"{actors[i]['name']} and {actors[j]['name']} activity envelopes overlap or are too close: {clearance:.3f} m")
    return dict(method='All-phase axis-aligned path bounds plus conservative body radii and robot tracking allowance',
                minimum_robot_route_clearance_m=min(r['clearance_m'] for r in robot),
                minimum_actor_clearance_m=min(r['clearance_m'] for r in pairs),robot_route=robot,actor_pairs=pairs)


class SeparationMonitor:
    """Check actual simulator poses each physics step, before body overlap."""
    def __init__(self,layout):
        self.config=layout.get('separation');self.samples=0;self.minimum_robot=float('inf');self.minimum_actors=float('inf')
        self.actors=layout['actors'];self.closest_pair=None
        self.radii=np.array([self.config['actor_radius_m'][a['kind']] for a in self.actors]) if self.config else None

    def check(self,robot,actors):
        if not self.config:return
        actors=np.asarray(actors)[:,:2];robot=np.asarray(robot)[:2]
        gaps=np.linalg.norm(actors-robot,axis=1)-self.radii-self.config['robot_radius_m']
        index=int(np.argmin(gaps));robot_gap=float(gaps[index]);pair_gap=float('inf');pair=None
        for i,j in itertools.combinations(range(len(actors)),2):
            gap=float(np.linalg.norm(actors[i]-actors[j])-self.radii[i]-self.radii[j])
            if gap<pair_gap:pair_gap=gap;pair=[self.actors[i]['name'],self.actors[j]['name']]
        self.samples+=1;self.minimum_robot=min(self.minimum_robot,robot_gap);self.minimum_actors=min(self.minimum_actors,pair_gap)
        self.closest_pair=['go2',self.actors[index]['name']] if robot_gap<pair_gap else pair
        if min(robot_gap,pair_gap)<self.config['stop_clearance_m']:
            raise RuntimeError(f'Simulation separation guard: {self.closest_pair} clearance {min(robot_gap,pair_gap):.3f} m; stopped before overlap')

    def status(self):
        if not self.config:return None
        return dict(enabled=True,source='Simulator entity poses; scenario guard, not sensor-based autonomous avoidance',
                    checked_physics_steps=self.samples,minimum_robot_actor_clearance_m=self.minimum_robot if self.samples else None,
                    minimum_actor_actor_clearance_m=self.minimum_actors if self.samples else None,
                    stop_clearance_m=self.config['stop_clearance_m'])
