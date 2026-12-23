"""Body extent coverage must preserve actual observations and modality isolation."""
from dataclasses import replace
import numpy as np
from go2sim.core.body_boxes import person_display_box, set_person_display_boxes
from go2sim.core.observations import Detection, detect_rgb, fuse
from go2sim.core.sensors import SensorFrame, project


def human_frame():
    rgb=np.full((240,424,3),80,np.uint8)
    K=np.array([[300.,0.,212.],[0.,300.,120.],[0.,0.,1.]])
    R=np.array([[1.,0.,0.],[0.,0.,1.],[0.,-1.,0.]])
    origin=np.array([0.,-5.,.5])
    uv,_=project(np.array([[-.19,0,1.42],[.19,0,.82]]),origin,R,K)
    x0,y0=np.floor(uv.min(axis=0)).astype(int);x1,y1=np.ceil(uv.max(axis=0)).astype(int)
    rgb[y0:y1,x0:x1]=[15,85,240]
    depth=np.zeros(rgb.shape[:2],np.float32);depth[y0:y1,x0:x1]=5.
    return SensorFrame(0.,rgb,depth,np.empty((0,3)),origin,np.eye(3),origin,R,K)


def test_projected_extent_covers_head_and_feet_without_changing_localization():
    frame=human_frame();detections=fuse(frame,detect_rgb(frame.rgb));assert len(detections)==1
    d=detections[0];before_box=list(d.bbox);before_mask=d.mask.copy();before_position=d.position.copy()
    before_mono=d.rgb_mono_position.copy()
    set_person_display_boxes(frame,detections)
    head_feet,_=project(np.array([[0.,0.,1.79],[0.,0.,.03]]),frame.camera_origin,frame.camera_rotation,frame.K)
    x,y,w,h=d.display_bbox
    assert np.all((head_feet[:,0]>=x)&(head_feet[:,0]<x+w))
    assert np.all((head_feet[:,1]>=y)&(head_feet[:,1]<y+h))
    assert h>before_box[3]*2
    assert d.bbox==before_box
    np.testing.assert_array_equal(d.mask,before_mask)
    np.testing.assert_array_equal(d.position,before_position)
    np.testing.assert_array_equal(d.rgb_mono_position,before_mono)


def test_rgb_only_extent_does_not_depend_on_depth_or_lidar():
    f=human_frame();d=detect_rgb(f.rgb)[0]
    d.position=np.array([0.,0.,1.])
    box=person_display_box(f,d,'rgb_only')
    altered=replace(f,depth=np.full_like(f.depth,99),points=np.array([[100.,100.,100.]]))
    assert person_display_box(altered,d,'rgb_only')==box
    assert box[1]<d.bbox[1] and box[1]+box[3]>d.bbox[1]+d.bbox[3]


def test_body_box_clips_to_frame_and_preserves_other_detectors():
    f=human_frame();d=Detection('person',[0,0,12,20],np.zeros(f.depth.shape,bool))
    box=person_display_box(f,d,'rgb_only')
    assert box[0]==0 and box[1]==0 and box[0]+box[2]<=f.rgb.shape[1]
    d.kind='cart';assert person_display_box(f,d) is None
    d.kind='person';d.confidence=.8;assert person_display_box(f,d) is None


def cart_frame():
    f=human_frame();rgb=np.full_like(f.rgb,80);depth=np.zeros_like(f.depth)
    uv,_=project(np.array([[-.38,0.,.88],[.38,0.,.28]]),f.camera_origin,f.camera_rotation,f.K)
    x0,y0=np.floor(uv.min(axis=0)).astype(int);x1,y1=np.ceil(uv.max(axis=0)).astype(int)
    rgb[y0:y1,x0:x1]=[255,64,6];depth[y0:y1,x0:x1]=5.
    return replace(f,rgb=rgb,depth=depth)


def test_cart_extent_covers_deck_wheels_and_load_without_changing_measurements():
    from go2sim.core.body_boxes import set_target_display_boxes
    f=cart_frame();dets=fuse(f,detect_rgb(f.rgb));assert len(dets)==1 and dets[0].kind=='cart'
    d=dets[0];bbox=list(d.bbox);mask=d.mask.copy();position=d.position.copy();mono=d.rgb_mono_position.copy()
    set_target_display_boxes(f,dets)
    points=np.array([[x,y,z] for x in [-.46,.46] for y in [-.33,.33] for z in [.02,.88]])
    uv,_=project(points,f.camera_origin,f.camera_rotation,f.K);x,y,w,h=d.display_bbox
    assert np.all((uv[:,0]>=x)&(uv[:,0]<x+w)&(uv[:,1]>=y)&(uv[:,1]<y+h))
    assert d.display_bbox[3]>bbox[3] and d.display_bbox[2]>bbox[2]
    assert d.bbox==bbox
    for actual,expected in [(d.mask,mask),(d.position,position),(d.rgb_mono_position,mono)]:np.testing.assert_array_equal(actual,expected)


def test_rgb_only_cart_box_preserves_sensor_isolation_and_frame_boundaries():
    from go2sim.core.body_boxes import cart_display_box
    f=cart_frame();d=detect_rgb(f.rgb)[0];a=cart_display_box(f,d,'rgb_only')
    b=cart_display_box(replace(f,depth=np.zeros_like(f.depth),points=np.array([[99.,99.,99.]])),d,'rgb_only')
    assert a==b and a[1]+a[3]>d.bbox[1]+d.bbox[3]
    d.bbox=[410,220,14,20];a=cart_display_box(f,d,'rgb_only')
    assert a[0]+a[2]<=424 and a[1]+a[3]<=240
