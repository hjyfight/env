"""Passive Go2 visualization: measured qpos and mj_forward, no physics stepping."""
import xml.etree.ElementTree as ET
import numpy as np
import mujoco
from .world import ROOT


MOTOR_ORDER = [f'{leg}_{joint}_joint' for leg in ('FR','FL','RR','RL') for joint in ('hip','thigh','calf')]


def apply_measured_state(model, data, pose=None, joints=None):
    if pose is not None:
        p=np.asarray(pose['position'],float); q=np.asarray(pose['quaternion_xyzw'],float)
        if p.shape!=(3,) or q.shape!=(4,) or not np.isfinite(np.r_[p,q]).all() or np.linalg.norm(q)<1e-8:
            raise ValueError('Invalid measured robot pose')
        data.qpos[:3]=p; q=q/np.linalg.norm(q); data.qpos[3:7]=q[[3,0,1,2]]
    if joints is not None:
        q=np.asarray(joints,float)
        if q.shape!=(12,) or not np.isfinite(q).all():
            raise ValueError('Expected 12 finite Unitree motor positions')
        for name,position in zip(MOTOR_ORDER,q):
            data.qpos[model.jnt_qposadr[model.joint(name).id]]=position
    data.qvel[:]=0; data.ctrl[:]=0
    mujoco.mj_forward(model,data)


class PassiveView:
    def __init__(self):
        root=ET.parse(ROOT/'assets/unitree_go2/go2.xml').getroot()
        root.find('compiler').set('meshdir',str(ROOT/'assets/unitree_go2/assets'))
        # The display model does not even contain an actuator block.
        for tag in ('actuator','keyframe'):
            element=root.find(tag)
            if element is not None:root.remove(element)
        visual=ET.SubElement(root,'visual'); ET.SubElement(visual,'global',offwidth='640',offheight='360')
        ET.SubElement(visual,'map',znear='.005',zfar='80')
        world=root.find('worldbody')
        ET.SubElement(world,'light',pos='0 0 5',dir='0 0 -1',ambient='.5 .5 .5',diffuse='.8 .8 .8')
        self.model=mujoco.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
        self.data=mujoco.MjData(self.model); self.data.qpos[:3]=0; self.data.qpos[3]=1
        apply_measured_state(self.model,self.data,joints=[0,.9,-1.8]*4)
        self.renderer=mujoco.Renderer(self.model,height=360,width=640,max_geom=2500)
        self.view=mujoco.MjvCamera(); self.view.distance=2.2; self.view.azimuth=135; self.view.elevation=-25
        self.option=mujoco.MjvOption(); self.option.geomgroup[3]=0

    def image(self, pose, joints, points=None, follow=True):
        # No z correction: the view displays the measured odometry reference.
        if pose is None:pose=dict(position=[0,0,0],quaternion_xyzw=[0,0,0,1])
        if joints is None:joints=[0,.9,-1.8]*4
        apply_measured_state(self.model,self.data,pose,joints)
        self.view.lookat[:]=self.data.qpos[:3] if follow else [0,0,0]
        self.view.distance=2.2 if follow else 12
        self.renderer.update_scene(self.data,camera=self.view,scene_option=self.option)
        scene=self.renderer.scene
        if points is not None:
            pts=points[::max(1,len(points)//1400)]
            for p in pts:
                if scene.ngeom>=scene.maxgeom:break
                color=np.array([.22,.7,.6,.7],np.float32)
                mujoco.mjv_initGeom(scene.geoms[scene.ngeom],mujoco.mjtGeom.mjGEOM_SPHERE,
                                   np.array([.018,.018,.018]),p.astype(float),np.eye(3).ravel(),color)
                scene.ngeom+=1
        return self.renderer.render().copy()

    def close(self):
        self.renderer.close()
