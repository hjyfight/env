import numpy as np
from go2sim.sensors import SensorFrame, project, unproject
from go2sim.perception import detect_rgb, fuse, Tracker, Detection, merge_fragments
from go2sim.world import rotation

def test_projection_round_trip_with_nonzero_extrinsics():
    K=np.array([[420.,0,319.5],[0,420.,179.5],[0,0,1]])
    R=rotation([13,-9,37]);origin=np.array([1.2,-.4,.6])
    uv=np.array([[0,0],[200,150],[639,359]],float);depth=np.array([1.,4.,8.])
    p=unproject(uv,depth,origin,R,K)
    actual_uv,actual_depth=project(p,origin,R,K)
    np.testing.assert_allclose(actual_uv,uv,atol=1e-10)
    np.testing.assert_allclose(actual_depth,depth,atol=1e-10)

def test_fusion_rejects_background_returns_and_uses_both_sensors():
    rgb=np.full((60,80,3),60,np.uint8);rgb[20:40,30:50]=[15,85,240]
    depth=np.zeros((60,80),np.float32);depth[20:40,30:50]=4.0
    K=np.array([[60.,0,39.5],[0,60.,29.5],[0,0,1.]])
    points=np.array([[-.1,0,4.1],[.1,0,4.1],[0,.1,4.1],[0,0,10.]])
    frame=SensorFrame(0,rgb,depth,points,np.zeros(3),np.eye(3),np.zeros(3),np.eye(3),K)
    found=fuse(frame,detect_rgb(rgb))
    assert len(found)==1 and found[0].kind=='person'
    assert found[0].source=='rgbd+lidar' and found[0].lidar_count==3
    assert 4.0 < found[0].position[2] < 4.1
    frame.points=np.empty((0,3))
    fallback=fuse(frame,detect_rgb(rgb))[0]
    assert fallback.source=='rgbd' and abs(fallback.position[2]-4)<1e-6

def test_track_identity_survives_short_occlusion_then_expires():
    tracker=Tracker()
    def detection(x):
        return Detection('person',[0,0,10,10],np.ones((10,10),bool),np.array([x,0.,1.]),4,'rgbd+lidar')
    for k in range(8):
        tracks=tracker.update([detection(k*.04)],k*.1)
    id=tracks[0]['id']
    predicted=tracker.update([],1.)
    assert predicted[0]['id']==id and not predicted[0]['observed']
    tracks=tracker.update([detection(.44)],1.1)
    assert tracks[0]['id']==id and tracks[0]['observed']
    assert tracker.update([],3.2)==[]

def test_tracker_does_not_associate_different_classes():
    tracker=Tracker()
    def detections():
        return [Detection(k,[0,0,1,1],np.ones((1,1),bool),np.array([0.,0.,0.]),2,'rgbd+lidar') for k in ['cart','person']]
    tracker.update(detections(),0)
    tracks=tracker.update(list(reversed(detections())),.1)
    assert {(tr['id'],tr['kind']) for tr in tracks}=={(1,'cart'),(2,'person')}

def test_occluded_cart_fragments_merge_without_merging_distant_cart():
    pieces=[]
    for x,y in [(1.,.1),(4.,0.),(1.25,.3),(1.4,.05)]:
        mask=np.zeros((10,10),bool);mask[2:5,2:5]=True
        pieces.append(Detection('cart',[2,2,3,3],mask,np.array([x,y,.6]),3,'rgbd+lidar'))
    merged=merge_fragments(pieces)
    assert len(merged)==2
    assert merged[0].lidar_count==9 and merged[1].lidar_count==3
