"""Single-arm, eight-motor drawer task. No approach, grasp or pull in step().

A mock wrist camera reports quantized 2-D features only. The unactuated
slide, contacts and absolute poses are privileged reward and offline teacher
signals. The right arm stays parked under position servo control.
"""
from xml.etree import ElementTree as ET
import mujoco as mj
import numpy as np

import drawer
import rig

LABELS = [f'L_joint{i}' for i in range(1, 8)] + ['L_gripper']


class Task:
    dim, horizon, dt = 8, 350, .020
    camera = drawer.Task.camera

    def __init__(self):
        root = rig.scene()
        drawer.cabinet(root)
        world = root.find('worldbody')
        # One stationary mount per episode. Its pose is only set in reset().
        base = ET.SubElement(world, 'body', name='drawer_base', mocap='true')
        for name in ('cabinet', 'tool_drawer'):
            child = world.find(f'body[@name="{name}"]')
            world.remove(child)
            base.append(child)
        m, self.d = rig.build(root)
        self.m = m
        self.ik = rig.IK(m, 'L')
        self._nstep = round(self.dt / m.opt.timestep)
        self._handle = m.geom('handle').id
        self._pads = [m.geom(f'L_4C2_{s}_3').id for s in 'lr']
        self._wrist = m.body('L_4C2_base_link').id
        self._base = m.body('drawer_base').mocapid[0]
        self._force = np.empty(6)
        self.read = m.actuator_trnid[:8, 0].copy()
        self.rate = np.array([.80]*7 + [1.40])
        self.lo, self.hi = m.actuator_ctrlrange[:8].T.copy()
        assert m.nu == 16 and m.joint('slide').qposadr[0] == m.nq - 1
        assert m.joint('slide').id not in m.actuator_trnid[:, 0]

    def reset(self, seed):
        rng = np.random.default_rng(seed)
        m, d = self.m, self.d
        mj.mj_resetData(m, d)
        m.dof_frictionloss[-1] = rng.uniform(.50, 1.20)
        m.dof_damping[-1] = rng.uniform(3., 7.)
        d.mocap_pos[self._base] = [rng.uniform(-.007, .007), rng.uniform(-.016, .016), 0.]
        start = rng.uniform([.284, .319, .641], [.322, .371, .684])
        q = self.ik.solve(rig.SEEDS['pick']['q'][0], start, drawer.ORIENTATION, iterations=30)
        d.qpos[:7] = q
        d.qpos[7:13] = rng.uniform(.11, .19)
        d.qpos[13:20] = rig.SEEDS['pick_up']['q'][1]
        d.qpos[20:26] = .20
        d.qpos[-1] = rng.uniform(0., .018)
        d.ctrl[:] = d.qpos[m.actuator_trnid[:, 0]]
        mj.mj_forward(m, d)
        self.start_slide = float(d.qpos[-1])
        self.steps = self.stage = self.held = self.settled = 0
        self.bilateral = self.best = self.peak = self.depth = 0.
        self.bad = False
        self.last = np.zeros(8)
        self.contact = np.zeros(2)
        return self.observe()

    def tcp(self):
        return self.d.xpos[self._wrist] + .13*self.d.xmat[self._wrist].reshape(3, 3)[:, 2]

    def observe(self):
        d = self.d
        q = d.qpos[self.read]
        # Two handle markers at the painted bands, projected to a 320x240
        # pinhole camera attached to the wrist. No depth or slide is emitted.
        markers = d.geom_xpos[self._handle] + [[0., -.048, .0145], [0., .048, .0145]]
        xyz = (markers - d.xpos[self._wrist]) @ d.xmat[self._wrist].reshape(3, 3)
        xyz[:, 1] -= .045
        uv = np.rint(140 * xyz[:, :2] / np.maximum(.03, xyz[:, 2:]))
        visible = (xyz[:, 2] > .03) & (np.abs(uv) < [160, 120]).all(axis=1)
        vision = np.column_stack((uv / [160, 120] * visible[:, None], visible))
        return np.concatenate((q, d.qvel[self.read], (d.ctrl[:8] - q)/.1,
                               vision.ravel(), self.last)).astype(np.float32)

    def _contacts(self):
        self.contact.fill(0.)
        for i, c in enumerate(self.d.contact):
            self.depth = max(self.depth, -float(c.dist))
            a, b = map(int, c.geom)
            if a == self._handle:
                a, b = b, a
            if b == self._handle and a in self._pads:
                mj.mj_contactForce(self.m, self.d, i, self._force)
                self.contact[self._pads.index(a)] += self._force[0]
            else:
                self.bad = True
        self.peak = max(self.peak, float(self.contact.max()))

    def step(self, action):
        m, d = self.m, self.d
        a = np.clip(np.asarray(action, dtype=float).reshape(8), -1., 1.)
        target = d.ctrl[:8] + self.rate*self.dt*a
        q = d.qpos[self.read]
        d.ctrl[:8] = np.clip(np.clip(target, q - .095, q + .095), self.lo, self.hi)
        self.steps += 1
        # Count displacement only while both physical pads load the handle.
        # Backtracking subtracts progress, including when the jaws are open.
        for _ in range(self._nstep):
            previous = d.qpos[-1]
            mj.mj_step(m, d)
            self._contacts()
            change = d.qpos[-1] - previous
            if self.contact.min() > .2 or change < 0.:
                self.bilateral = max(0., self.bilateral + change)
        slide = float(d.qpos[-1])
        tcp = self.tcp()
        dist = np.linalg.norm(tcp - d.geom_xpos[self._handle])
        held = self.contact.min() > .2
        released = self.contact.max() < .02 and d.qpos[self.read[-1]] < .275
        self.held = self.held + 1 if held else 0
        before = self.stage
        if before == 0 and self.held >= 4 and slide < .036:
            self.stage = 1
        elif before == 1 and self.bilateral > .130 and slide > .15:
            self.stage = 2
        elif before == 2 and released and slide > .15:
            self.stage = 3
        stable = released and slide > .15 and tcp[2] > drawer.HEIGHT + .072 and abs(d.qvel[-1]) < .015
        self.settled = self.settled + 1 if self.stage == 3 and stable else 0
        failed = self.bad or self.depth > .0015 or self.peak > 65.
        if self.settled >= 15 and not failed:
            self.stage = 4
        success = self.stage == 4
        progress = (np.exp(-dist/.045) + .25*min(1., self.contact.min()/.2) if before == 0 else
                    self.bilateral/.15 if before == 1 else
                    np.clip((.58 - d.qpos[self.read[-1]])/.32, 0., 1.) if before == 2 else
                    np.clip((tcp[2] - drawer.HEIGHT)/.09, 0., 1.))
        reward = 2.*max(0., progress - self.best) - .005 - .004*np.square(a-self.last).mean()
        self.best = max(self.best, progress)
        if self.stage > before:
            reward += (0., 2., 4., 2., 7.)[self.stage]
            self.best = 0.
        reward -= .001*max(0., self.contact.max()-18.) + .001*np.square(a).mean()
        if failed:
            reward -= 3.
        self.last = a.copy()
        info = dict(success=bool(success), stage=int(self.stage), open_mm=round(slide*1000, 2),
                    bilateral_mm=round(float(self.bilateral)*1000, 2), peak_N=round(self.peak, 2),
                    contact_N=self.contact.round(2).tolist(), collision=self.bad,
                    depth_mm=round(self.depth*1000, 4), stable_s=self.settled*self.dt)
        return self.observe(), float(reward), bool(success or failed or self.steps >= self.horizon), info

    def expert(self):
        """Offline teacher. Return joint actions without modifying the environment."""
        ctrl = self.d.ctrl[:8]
        point = self.ik.pose(ctrl[:7])[0]
        handle = self.d.geom_xpos[self._handle].copy()
        delta = handle - point
        grip = .145
        if self.d.qpos[-1] >= .163:
            delta = np.zeros(3)
            if ctrl[7] < .265:
                delta[2] = drawer.HEIGHT + .104 - point[2]
        elif np.linalg.norm(delta[:2]) > .009 and ctrl[7] < .3:
            delta[2] += .041
        else:
            if delta[2] > -.009 or ctrl[7] > .27:
                grip = .595
            if ctrl[7] > .585:
                delta[0] = -.060
        velocity = np.clip(delta * [2.85, 2.6, 2.], [-.091, -.11, -.128], [.15, .11, .128])
        target = point + self.dt*velocity
        q = self.ik.solve(ctrl[:7], target, drawer.ORIENTATION, iterations=4)
        dg = np.clip(5.*(grip-ctrl[7]), -1.1, 1.1)
        speed = np.r_[(q-ctrl[:7])/self.dt, dg]
        return np.clip(speed/self.rate, -1., 1.).astype(np.float32)
