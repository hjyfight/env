"""Real person instance segmentation using a local, exported YOLOv8 TorchScript.

Runtime needs only the already installed Torch, OpenCV and NumPy. No model
downloads, Ultralytics import or detector-derived robot control occur here.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import time
import cv2
import numpy as np
from .perception import Detection
from .world import ROOT


def letterbox(rgb, size):
    h,w=rgb.shape[:2]; gain=min(size/w,size/h)
    width,height=round(w*gain),round(h*gain)
    left,top=(size-width)//2,(size-height)//2
    canvas=np.full((size,size,3),114,np.uint8)
    canvas[top:top+height,left:left+width]=cv2.resize(rgb,(width,height))
    return canvas,dict(gain=gain,left=left,top=top,width=width,height=height,original_width=w,original_height=h)


def decode_person_instances(prediction, prototypes, geometry, confidence=.35, iou=.45, max_detections=20):
    """YOLOv8-seg raw heads: XYWH, 80 class probabilities, mask coefficients."""
    pred=np.asarray(prediction); proto=np.asarray(prototypes)
    if pred.ndim!=3 or pred.shape[0]!=1 or proto.ndim!=4 or proto.shape[0]!=1:
        raise ValueError('Unexpected YOLOv8 output dimensions')
    mask_channels=proto.shape[1]
    if pred.shape[1]!=4+80+mask_channels:
        raise ValueError('Expected the exported COCO YOLOv8 segmentation head')
    rows=pred[0].T
    # COCO class 0 is person. Other classes are never relabelled as people.
    selected=rows[np.isfinite(rows).all(axis=1) & (rows[:,4]>=confidence) & (np.argmax(rows[:,4:84],axis=1)==0)]
    if not len(selected):return []
    boxes=np.column_stack([selected[:,0]-selected[:,2]/2,selected[:,1]-selected[:,3]/2,selected[:,2:4]])
    keep=cv2.dnn.NMSBoxes(boxes.tolist(),selected[:,4].tolist(),confidence,iou)
    keep=np.asarray(keep,dtype=int).reshape(-1)[:max_detections]
    h,w=geometry['original_height'],geometry['original_width']; gain=geometry['gain']
    results=[]
    for idx in keep:
        row=selected[idx]; x,y,bw,bh=boxes[idx]
        x1=int(np.clip(np.floor((x-geometry['left'])/gain),0,w))
        y1=int(np.clip(np.floor((y-geometry['top'])/gain),0,h))
        x2=int(np.clip(np.ceil((x+bw-geometry['left'])/gain),0,w))
        y2=int(np.clip(np.ceil((y+bh-geometry['top'])/gain),0,h))
        if x2<=x1 or y2<=y1:continue
        logits=(row[84:]@proto[0].reshape(mask_channels,-1)).reshape(proto.shape[2:])
        size=max(geometry['width']+2*geometry['left'],geometry['height']+2*geometry['top'])
        # Use the actual model size, including the one-pixel asymmetric pad.
        size=geometry.get('size',size)
        logits=cv2.resize(logits,(size,size),interpolation=cv2.INTER_LINEAR)
        cropped=logits[geometry['top']:geometry['top']+geometry['height'],geometry['left']:geometry['left']+geometry['width']]
        mask=cv2.resize(cropped,(w,h),interpolation=cv2.INTER_LINEAR)>0
        box_mask=np.zeros((h,w),bool);box_mask[y1:y2,x1:x2]=True;mask &= box_mask
        if np.count_nonzero(mask)<6:continue
        results.append(Detection('person',[x1,y1,x2-x1,y2-y1],mask,confidence=float(row[4])))
    return results


class PersonDetector:
    def __init__(self, cfg):
        self.cfg=dict(cfg);self.kind=cfg['kind'];self.hog=None;self.model=None;self.last_key=None;self.cached=[]
        self.info=dict(kind=self.kind,name='disabled',inference_ms=0.,confidence_threshold=cfg.get('min_score',0),classes=[])
        if self.kind=='hog':
            self.hog=cv2.HOGDescriptor();self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
            self.info.update(name='HOG person baseline',classes=['person'])
        elif self.kind=='yolov8_torchscript':
            import torch
            torch.set_num_threads(int(cfg.get('threads',2)));self.torch=torch
            path=Path(cfg['model']);path=path if path.is_absolute() else ROOT/path
            if not path.is_file():raise FileNotFoundError(f'Person detection model is missing: {path}')
            extra={'config.txt':''};self.model=torch.jit.load(str(path),map_location='cpu',_extra_files=extra).eval()
            metadata=json.loads(extra['config.txt'])
            names=metadata.get('names',{})
            person=names.get('0',names.get(0)) if isinstance(names,dict) else names[0]
            if person!='person':raise ValueError('This exported checkpoint does not have person as COCO class 0')
            self.size=int(cfg.get('image_size',640))
            if metadata.get('imgsz')!=[self.size,self.size]:raise ValueError('Detector size does not match the exported checkpoint')
            self.info.update(name='YOLOv8n-seg',classes=['person'],model=str(path),image_size=self.size)
            with torch.inference_mode():self.model(torch.zeros(1,3,self.size,self.size))
        elif self.kind!='none':raise ValueError('Real detector must be none, hog or yolov8_torchscript')

    def detect(self, rgb, key=None):
        # Both panels use the same input frame and share one inference cache.
        if key is not None and key==self.last_key:return copy.deepcopy(self.cached)
        started=time.monotonic()
        if self.model is not None:
            image,geometry=letterbox(rgb,self.size);geometry['size']=self.size
            tensor=self.torch.from_numpy(np.ascontiguousarray(image.transpose(2,0,1))).float().unsqueeze(0)/255
            with self.torch.inference_mode():pred,proto=self.model(tensor)
            detections=decode_person_instances(pred.numpy(),proto.numpy(),geometry,
                self.cfg['min_score'],self.cfg.get('iou_threshold',.45))
        elif self.hog is not None:
            detections=self.detect_hog(rgb)
        else:detections=[]
        self.info.update(inference_ms=round((time.monotonic()-started)*1000,1),
                         detected=len(detections),max_confidence=max((d.confidence or 0 for d in detections),default=0))
        self.last_key=key;self.cached=copy.deepcopy(detections)
        return detections

    def detect_hog(self, rgb):
        h,w=rgb.shape[:2];factor=640/w
        work=cv2.resize(rgb,(640,max(128,int(h*factor))))
        boxes,scores=self.hog.detectMultiScale(work,winStride=(8,8),padding=(8,8),scale=1.08)
        results=[]
        for box,score in zip(boxes,scores):
            if float(score)<self.cfg['min_score']:continue
            x,y,bw,bh=(box/factor).astype(int);x=max(0,x);y=max(0,y);bw=min(bw,w-x);bh=min(bh,h-y)
            if bw<=0 or bh<=0:continue
            mask=np.zeros((h,w),bool);mask[y+bh//5:y+4*bh//5,x+bw//4:x+3*bw//4]=True
            results.append(Detection('person',[int(x),int(y),int(bw),int(bh)],mask))
        return results
