"""Torque-controlled Go2 policy inference. No base-pose animation or real-robot SDK."""
import numpy as np
import mujoco
import torch
import yaml
from .world import ROOT


class Locomotion:
    def __init__(self, model, data):
        torch.set_num_threads(1)
        path = ROOT / 'assets/rl_sar/policy/go2'
        self.cfg = yaml.safe_load((path / 'robot_lab/config.yaml').read_text())['go2/robot_lab']
        names = yaml.safe_load((path / 'base.yaml').read_text())['go2']['joint_names']
        joints = [model.joint(name).id for name in names]
        self.qidx = np.array([model.jnt_qposadr[j] for j in joints])
        self.vidx = np.array([model.jnt_dofadr[j] for j in joints])
        self.aidx = np.array([np.where(model.actuator_trnid[:, 0] == j)[0][0] for j in joints])
        self.default = np.array(self.cfg['default_dof_pos'])
        self.scale = np.array(self.cfg['action_scale'])
        self.kp = np.array(self.cfg['rl_kp'])
        self.kd = np.array(self.cfg['rl_kd'])
        self.policy = torch.jit.load(str(path / 'robot_lab/policy.pt'), map_location='cpu').eval()
        self.action = np.zeros(12, dtype=np.float32)
        self.target = self.default.copy()
        self.counter = 0
        self.model, self.data = model, data
        data.qpos[self.qidx] = self.default

    def step(self, command):
        d = self.data
        if self.counter % 4 == 0:
            R = d.xmat[self.model.body('base').id].reshape(3, 3)
            obs = np.concatenate([
                d.qvel[3:6] * .25,
                R.T @ [0., 0., -1.],
                command,
                d.qpos[self.qidx] - self.default,
                d.qvel[self.vidx] * .05,
                self.action,
            ]).astype(np.float32)
            with torch.inference_mode():
                self.action = self.policy(torch.from_numpy(np.clip(obs, -100, 100)[None])).numpy().ravel()
            if not np.isfinite(self.action).all():
                raise RuntimeError('Non-finite locomotion action')
            self.action = np.clip(self.action, -100, 100)
            self.target = self.default + self.scale * self.action
        tau = self.kp * (self.target - d.qpos[self.qidx]) - self.kd * d.qvel[self.vidx]
        d.ctrl[self.aidx] = np.clip(tau, -np.array(self.cfg['torque_limits']), self.cfg['torque_limits'])
        mujoco.mj_step(self.model, d)
        self.counter += 1


class RouteFollower:
    def __init__(self, speed, points=None):
        self.points = np.array(points if points is not None else [[-7.4, -2.8], [7.4, -2.8], [7.4, 2.8], [-7.4, 2.8]], dtype=float)
        self.index = 1
        self.speed = speed
        self.laps = 0

    def command(self, position, yaw):
        delta = self.points[self.index] - position[:2]
        distance = np.linalg.norm(delta)
        if distance < .5:
            self.index = (self.index + 1) % len(self.points)
            if self.index == 1:
                self.laps += 1
            delta = self.points[self.index] - position[:2]
        error = (np.arctan2(delta[1], delta[0]) - yaw + np.pi) % (2 * np.pi) - np.pi
        return np.array([self.speed * max(0.0, np.cos(error)), 0.0, np.clip(error * 1.4, -.7, .7)])
