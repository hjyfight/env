from types import SimpleNamespace as NS
import numpy as np
from go2sim.real_detector import letterbox, decode_person_instances, PersonDetector
from go2sim.real_session import RealSession
from go2sim.perception import Detection, annotate
from go2sim.sensors import SensorFrame


def test_letterbox_and_mask_projection_keep_original_coordinates():
    image=np.full((240,424,3),30,np.uint8)
    canvas,g=letterbox(image,640);g['size']=640
    assert canvas.shape==(640,640,3) and g['left']==0 and g['top']==139
    assert np.all(canvas[:139]==114)
    pred=np.zeros((1,86,3),np.float32);proto=np.ones((1,2,160,160),np.float32)
    # Two overlapping person anchors should become one instance.
    for i,score in [(0,.8),(1,.7)]:
        pred[0,:4,i]=[320,320,150,150];pred[0,4,i]=score;pred[0,84,i]=1
    # A non-person's person score alone must not classify it as a person.
    pred[0,:4,2]=[100,200,50,50];pred[0,4,2]=.5;pred[0,5,2]=.9;pred[0,84,2]=1
    dets=decode_person_instances(pred,proto,g,.35)
    assert len(dets)==1 and dets[0].confidence==np.float32(.8)
    det=dets[0];x,y,w,h=det.bbox
    assert det.mask.shape==(240,424) and np.count_nonzero(det.mask)==w*h
    assert 160<=x<=164 and 68<=y<=72 and 99<=w<=102 and 99<=h<=102


def test_empty_output_and_confidence_threshold_do_not_create_detections():
    _,g=letterbox(np.zeros((30,80,3),np.uint8),640);g['size']=640
    proto=np.ones((1,2,160,160),np.float32);pred=np.zeros((1,86,1),np.float32)
    pred[0,:4,0]=[320,320,200,200];pred[0,4,0]=.2;pred[0,84,0]=1
    assert decode_person_instances(pred,proto,g,.35)==[]
    assert decode_person_instances(pred[:,:,0:0],proto,g,.35)==[]


def test_shared_inference_cache_cannot_share_mutable_localization_results():
    detector=PersonDetector({'kind':'none','min_score':.35})
    count=[]
    detector.hog=object()
    def detect(_):
        count.append(1)
        return [Detection('person',[1,1,4,4],np.ones((10,10),bool),confidence=.8)]
    detector.detect_hog=detect
    image=np.zeros((10,10,3),np.uint8)
    first=detector.detect(image,key=(1,1));first[0].position=np.array([2,3,4.]);first[0].mask[:]=False
    second=detector.detect(image,key=(1,1))
    assert len(count)==1 and second[0].position is None and second[0].mask.all()
    detector.detect(image,key=(2,1));assert len(count)==2


def test_real_confidence_annotation_does_not_require_lidar_calibration():
    rgb=np.zeros((60,100,3),np.uint8)
    frame=SensorFrame(0,rgb,np.zeros((60,100)),np.empty((0,3)),np.zeros(3),np.eye(3),np.zeros(3),np.eye(3),np.eye(3))
    d=Detection('person',[30,20,20,30],np.zeros((60,100),bool),confidence=.8)
    result=annotate(frame,[d])
    assert result.sum()>0 and d.source=='unlocalized' and d.track_id is None
