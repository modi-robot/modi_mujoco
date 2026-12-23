"""Joint-space sorting with two independent moving belts and free objects.

Each step accepts sixteen normalized joint target increments. Neither the
policy path nor the reward invokes an IK controller. Only the offline teacher
and the initial pose calculation use inverse kinematics.
"""
import mujoco as mj
import numpy as np

import rig
import sorter

LABELS = [side + label for side in ("左", "右")
          for label in [*(f"J{n}" for n in range(1, 8)), "夹爪"]]
# Radians per second at full input, J1..J7, gripper, then the other arm.
SPEED = np.tile([.65, .65, .55, 1., .80, .85, .65, 1.12], 2)
MAX_LAG = np.tile([.075] * 7 + [.060], 2)


class Task:
    dim, horizon, dt = 16, 160, .040
    camera = sorter.Task.camera

    def __init__(self):
        self.m, self.d = sorter.model()
        self.substeps = round(self.dt / self.m.opt.timestep)
        self.read = self.m.actuator_trnid[:, 0].copy()
        self.lo, self.hi = self.m.actuator_ctrlrange.T
        self.wrists = np.array([self.m.body(f"{s}_4C2_base_link").id for s in "LR"])
        self.cargo = np.array([self.m.geom(f"cargo_{j}").id for j in range(2)])
        self.liner = np.array([[self.m.geom(f"liner_{i}_{j}").id for j in range(2)]
                               for i in range(2)])
        self.fingers = {}
        for i, side in enumerate("LR"):
            for j, jaw in enumerate("lr"):
                for link in "34":
                    idx = self.m.geom(f"{side}_4C2_{jaw}_{link}").id
                    self.fingers[idx] = (i, j)
        self.origin = np.array([[.308, y, .642, .065] for y in sorter.SIGNS * sorter.Y_FEED])
        self.initial = None

    def reset(self, seed):
        if self.initial is None:
            self.ik = [rig.IK(self.m, s) for s in "LR"]
            q = np.asarray(rig.SEEDS["pick"]["q"][0])
            self.rot = [f.pose(a)[1] for f, a in zip(self.ik, (q, -q))]
            self.initial = np.array([f.solve(a, p[:3], r, 24)
                                     for f, a, p, r in zip(self.ik, (q, -q), self.origin, self.rot)])
        d = self.d
        mj.mj_resetData(self.m, d)
        rng = np.random.default_rng(seed)
        self.freq = rng.uniform(.027, .049, size=2)
        self.order = rng.permutation(2)
        # Positions and belt velocities are sampled independently. There is
        # no fixed downstream point where waiting will intercept every part.
        self.X = rng.uniform(.322, .364, size=2)
        self.Y = sorter.SIGNS * sorter.Y_FEED + rng.uniform(-.014, .014, size=2)
        self.goal = np.column_stack((sorter.XC[self.order], sorter.SIGNS * sorter.Y_TRAY,
                                     np.full(2, sorter.TRAY + .03)))
        self.lanes = {self.cargo[j]: i for i, j in enumerate(self.order)}
        d.qpos[:26].reshape(2, 13)[:, :7] = self.initial
        d.qpos[:26].reshape(2, 13)[:, 7:] = self.origin[:, 3:]
        d.ctrl[:] = d.qpos[self.read]
        for i, j in enumerate(self.order):
            d.qpos[28 + j*7:31 + j*7] = [self.X[i], self.Y[i], sorter.FEED + .03002]
            d.qvel[28 + j*6] = -self.freq[i]
        d.qvel[26:28] = self.freq
        mj.mj_forward(self.m, d)
        self.t = self.stable = self.stage = 0
        self.hold = np.zeros(2, dtype=int)
        self.picked = np.zeros(2, dtype=bool)
        self.carried = np.zeros(2, dtype=bool)
        self.last = np.zeros(self.dim, dtype=np.float32)
        self.best = np.zeros(2)
        self.peak_force = self.peak_depth = 0.
        self.pixels = self._camera()
        self.previous = self.pixels.copy()
        return self.observe()

    def _camera(self):
        """Quantized pinhole projections of each colour patch, one per wrist.

        Ideal 640 by 480 detections, without occlusion or lighting noise.
        Depth is internal to projection and is never a policy feature.
        """
        d = self.d
        ids = self.cargo[self.order]
        top = d.geom_xpos[ids] + .030 * d.geom_xmat[ids].reshape(2, 3, 3)[:, :, 2]
        R = d.xmat[self.wrists].reshape(2, 3, 3)
        local = np.einsum("bi,bij->bj", top - d.xpos[self.wrists], R)
        uv = np.rint(320 * local[:, :2] / np.maximum(.001, local[:, 2:]))
        valid = (local[:, 2] > .01) & (np.abs(uv) < [320, 240]).all(axis=1)
        color = 2 * self.order - 1
        return np.column_stack((uv, color)) * valid[:, None]

    def observe(self):
        p = self.pixels
        flow = (p[:, :2] - self.previous[:, :2]) / 24.
        flow[(p[:, 2] == 0) | (self.previous[:, 2] == 0)] = 0.
        q = self.d.qpos[self.read]
        return np.concatenate((q, self.d.qvel[self.read], (self.d.ctrl - q)*10.,
                               (p / [64., 64., 1.]).flatten(), flow.clip(-2., 2.).flatten(),
                               self.last)).astype(np.float32)

    def _contacts(self):
        d = self.d
        forces = np.zeros((2, 2))
        correct = np.zeros(2, dtype=bool)
        collision = False
        # The model uses the elliptic contact cone. First constraint row
        # per active contact is the normal force in newtons.
        for c in d.contact:
            if c.efc_address < 0:
                continue
            a, b = c.geom
            self.peak_depth = max(self.peak_depth, -float(c.dist))
            if b in self.lanes:
                a, b = b, a
            if a not in self.lanes:
                collision = True
                continue
            lane = self.lanes[a]
            force = d.efc_force[c.efc_address]
            if b in self.fingers:
                arm, jaw = self.fingers[b]
                if arm != lane:
                    collision = True
                forces[arm, jaw] += force
            if b == self.liner[lane, self.order[lane]] and force > .001:
                correct[lane] = True
        self.peak_force = max(self.peak_force, float(forces.max()))
        return forces, correct, collision

    def step(self, action):
        a = np.asarray(action, dtype=np.float32).reshape(self.dim).clip(-1., 1.)
        d = self.d
        q = d.qpos[self.read]
        wish = d.ctrl + self.dt * SPEED * a
        d.ctrl[:] = np.clip(np.clip(wish, q - MAX_LAG, q + MAX_LAG), self.lo, self.hi)
        # Only the independent belt motors have externally supplied speeds.
        d.qvel[26:28] = self.freq
        mj.mj_step(self.m, d, nstep=self.substeps)
        d.mocap_pos[:, 0] = .42 - d.qpos[26:28] % .04  # tread marks only
        self.t += 1
        force, correct, collision = self._contacts()
        self.previous, self.pixels = self.pixels, self._camera()

        # State below is for scoring only, with no scripted transitions.
        pos = d.qpos[28:].reshape(2, 7)[self.order, :3]
        vel = d.qvel[28:].reshape(2, 6)[self.order]
        self.hold = np.where(force.min(axis=1) > .04, self.hold + 1, 0)
        self.picked |= self.hold >= 3
        self.carried |= (self.hold >= 3) & (pos[:, 2] > sorter.FEED + .073)
        released = (force.max(axis=1) < .02) & (d.qpos[self.read[[7, 15]]] < .25)
        settled = (np.linalg.norm(vel[:, :3], axis=1) < .03) & (np.linalg.norm(vel[:, 3:], axis=1) < .5)
        good = correct & self.carried & released & settled
        self.stable = self.stable + 1 if good.all() else 0
        drop = bool((pos[:, 2] < sorter.TRAY - .05).any())
        unsafe = collision or self.peak_depth > .003
        success = bool(self.stable >= 17 and not unsafe and not drop)
        tcp = d.xpos[self.wrists] + .13 * d.xmat[self.wrists].reshape(2, 3, 3)[:, :, 2]
        reach = np.linalg.norm(pos - tcp, axis=1)
        dist = np.linalg.norm(pos - self.goal, axis=1)
        potential = (np.exp(-reach*25) + self.picked*2. +
                     self.carried*(3. + 4.*np.exp(-dist*8)) + good*3.)
        reward = np.maximum(0., potential - self.best).sum() + 12.*success - .01
        reward -= 3.*(drop or unsafe) + .01*np.square(a-self.last).mean() + .002*np.square(a).mean()
        reward -= .001 * max(0., force.max() - 22.)
        self.best = np.maximum(self.best, potential)
        self.last = a.copy()
        self.stage = max(self.stage, int(self.picked.all()) + int(self.carried.all()) +
                         int(self.carried.all() and (dist < .115).all()) +
                         int(good.all()) + int(success))
        info = dict(success=success, stage=self.stage, picked=int(self.picked.sum()),
                    carried=int(self.carried.sum()), sorted=int(good.sum()),
                    stable_s=self.stable*self.dt, red_left=bool(self.order[0] == 0),
                    collision=bool(unsafe), peak_N=self.peak_force, penetration_mm=1000*self.peak_depth)
        return self.observe(), float(reward), bool(success or unsafe or drop or self.t >= self.horizon), info

    def expert(self):
        """Offline teacher only. Return joint increments without touching simulation state."""
        t = (self.t + 1) * self.dt

        def ramp(start, end):
            p = np.clip((t - start) / (end - start), 0., 1.)
            return p*p*(3 - 2*p)

        target = self.origin.copy()
        intercept = self.X - self.freq * min(t + .035, 1.39)
        target[:, 0] += ((intercept - target[:, 0])*ramp(0., .68) +
                         (self.goal[:, 0] - intercept)*ramp(1.96, 3.82))
        target[:, 1] += ((self.Y - target[:, 1])*ramp(0., 1.2) +
                         (self.goal[:, 1] - self.Y)*ramp(1.96, 3.82))
        target[:, 2] += (-.109*ramp(0., 1.2) + .098*ramp(1.38, 2.46)
                         - .077*ramp(3.37, 4.16) + .074*ramp(4.22, 4.95))
        target[:, 3] += .331*(ramp(.96, 1.50) - ramp(3.93, 4.48))
        desired = self.d.ctrl.copy().reshape(2, 8)
        for i, ik in enumerate(self.ik):
            desired[i, :7] = ik.solve(desired[i, :7], target[i, :3], self.rot[i], 3)
            desired[i, 7] = target[i, 3]
        return np.clip((desired.flatten() - self.d.ctrl) / (self.dt * SPEED), -1., 1.).astype(np.float32)
