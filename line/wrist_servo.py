"""Measured-joint feedback and wrist ray triangulation for the last centimetres.

No object pose, contact, simulator stage, elapsed episode time or stored path is
passed to this controller. The PPO commands carry the part into mutual view.
"""
import mujoco as mj
import numpy as np
import torch


def mv(a, b):
    return (a @ b[..., None])[..., 0]


def norm(a):
    return np.linalg.norm(a, axis=-1)


class WristServo:
    def __init__(self, model, n, alpha=.76, capture=.54, hold=.688):
        self.m, self.d = model, mj.MjData(model)
        self.ids = [model.body(s+"_4C2_base_link").id for s in "LR"]
        self.arm = np.r_[0:7, 8:15]
        self.dof = np.r_[0:7, 13:20]
        self.alpha, self.capture, self.hold = alpha, capture, hold
        self.state = np.zeros(n, dtype=int)
        self.tick = np.zeros(n, dtype=int)
        self.out = np.zeros((n, 16))
        self.I = np.eye(3)
        self.matrix = np.tile(.018*self.I, (n, 1, 1))
        self.rhs = mv(self.matrix, np.tile([.130, 0., .130], (n, 1)))
        self.initial = np.zeros((n, 3))
        self.debug = {}

    def kinematics(self, q):
        # FK and Jacobians use measured arm angles on a separate copy of MjData.
        n = len(q)
        b = np.empty((n, 2, 3))
        r = np.empty((n, 2, 3, 3))
        jac = np.empty((n, 2, 6, 7))
        tmp = np.empty((6, self.m.nv))
        for i, angles in enumerate(q):
            self.d.qpos[self.dof] = angles[self.arm]
            mj.mj_kinematics(self.m, self.d)
            mj.mj_comPos(self.m, self.d)
            for j, body in enumerate(self.ids):
                b[i, j] = self.d.xpos[body]
                r[i, j] = self.d.xmat[body].reshape(3, 3)
                mj.mj_jacBody(self.m, self.d, tmp[:3], tmp[3:], body)
                jac[i, j] = tmp[:, 13*j:13*j+7]
        return b, r, jac

    def act(self, obs, raw):
        o = obs.cpu().numpy()
        lo, hi = self.m.actuator_ctrlrange.T
        q = lo + (hi-lo) * (o[:, :16]+1) * .5
        ctrl = q + .1 * o[:, 32:48]
        b, r, jac = self.kinematics(q)
        uv = o[:, 64:].reshape(-1, 2, 4, 3)[:, :, 1]
        # Reproject each visible board-end pixel into the left wrist frame.
        rot = r[:, 0].transpose(0, 2, 1)
        loaded = (q[:, 7] > .565) & (q[:, 7] < .692) & (ctrl[:, 7] > q[:, 7]+.008)
        for j, shift in enumerate((.055, -.055)):
            visible = (uv[:, j, 2] > .5) & loaded & (self.state < 2)
            origin = mv(rot, b[:, j] - b[:, 0] - shift*r[:, j, :, 1])
            ray = mv(rot @ r[:, j], np.column_stack((1.2*uv[:, j, :2], np.ones(len(q)))))
            ray /= norm(ray)[:, None]
            E = self.I - ray[:, :, None] * ray[:, None, :]
            self.matrix[visible] = .965*self.matrix[visible] + E[visible]
            self.rhs[visible] = .965*self.rhs[visible] + mv(E, origin)[visible]
        estimate = np.linalg.solve(self.matrix, self.rhs[..., None])[..., 0]
        estimate = estimate.clip([.103, -.026, .091], [.155, .026, .157])
        lever = mv(r[:, 0], estimate)
        goal = b[:, 0] + lever
        tip = b + r[:, :, :, 2]*.130
        delta = goal - tip[:, 1]
        gap = norm(delta)
        visible = (uv[:, 1, 2] > .5) & (np.abs(uv[:, 1, 0]) < self.capture)
        self.state[(self.state == 0) & loaded & visible & (gap < .112)] = 1
        # Relative position plus opposed jaw axes. Both arms share the correction.
        desired = r[:, 0] * np.array([-1., -1., 1.])
        angular = np.cross(r[:, 1].transpose(0, 2, 1), desired.transpose(0, 2, 1)).sum(1)*.5
        for j, offset in enumerate((lever, tip[:, 1]-b[:, 1])):
            jac[:, j, :3] += np.cross(jac[:, j, 3:].transpose(0, 2, 1),
                                      offset[:, None]).transpose(0, 2, 1)
        J = np.concatenate((-jac[:, 0], jac[:, 1]), axis=2)
        J[:, 3:] *= .12
        e = np.column_stack((delta, .12*angular))
        def damped(A, v):
            At = A.transpose(0, 2, 1)
            return mv(At, np.linalg.solve(A @ At + .0012*np.eye(6), v[..., None])[..., 0])
        def limited(A, v, cols):
            sol = damped(A, v)
            for _ in range(3):
                locked = (((ctrl[:, cols] >= hi[cols] - .012) & (sol > 0)) |
                          ((ctrl[:, cols] <= lo[cols] + .012) & (sol < 0)))
                if not locked.any():
                    break
                A = A * (~locked[:, None, :])
                sol = damped(A, v)
            return sol
        correction = limited(J, e, self.arm)
        # A soft velocity limit keeps the wrists from pulling against each other.
        approach = 6. * correction / .58
        approach /= np.maximum(1., np.max(abs(approach), axis=1, keepdims=True)/.85)
        aligned = (gap < .008) & (norm(angular) < .135)
        self.tick = np.where((self.state == 1) & aligned, self.tick+1,
                             np.where(self.state == 1, 0, self.tick))
        close = (self.state == 1) & (self.tick >= 4)
        self.state[close], self.tick[close] = 2, 0
        stalled = ((q[:, 15] > .565) & (q[:, 15] < .668)
                   & (ctrl[:, 15] - q[:, 15] > .012) & (np.abs(o[:, 31]) < .14))
        self.tick = np.where((self.state == 2) & stalled, self.tick+1,
                             np.where(self.state == 2, 0, self.tick))
        transfer = (self.state == 2) & (self.tick >= 7)
        self.state[transfer] = 3
        # Once unloaded, inhibit the old grasp command and clear the board
        # in the local outwards/upwards direction, never through its centre.
        withdraw = (self.state == 3) & (q[:, 7] < .485)
        self.state[withdraw] = 4
        self.initial[withdraw] = tip[withdraw, 0]
        away = -.55*r[:, 0, :, 0] - .835*r[:, 0, :, 2]
        remaining = (.085 - ((tip[:, 0]-self.initial)*away).sum(-1)).clip(0., .033)
        retreat = limited(jac[:, 0], np.column_stack((away*remaining[:, None],
                                                     np.zeros_like(away))), self.arm[:7])*4.5/.58
        retreat = retreat.clip(-.63, .63)
        cmd = raw.cpu().numpy().astype(float)
        inactive = self.state == 0
        arms = np.zeros_like(approach)
        arms[self.state == 1] = approach[self.state == 1]
        arms[self.state == 4, :7] = retreat[self.state == 4]
        cmd[:, self.arm] = np.where(inactive[:, None], cmd[:, self.arm], arms)
        for j, target in [(7, np.where(self.state < 3, self.hold, .32)),
                          (15, np.where(self.state < 2, .05, self.hold))]:
            rate = ((target-ctrl[:, j]) / .051).clip(-.76, .76)
            cmd[:, j] = np.where(inactive, cmd[:, j], rate)
        change = cmd - self.out
        alpha = np.where(inactive[:, None], self.alpha, .30)
        change[:, self.arm] = (change[:, self.arm] * alpha).clip(-.38, .38)
        change[:, [7, 15]] *= np.where(inactive[:, None], .92, .72)
        self.out += change
        self.debug = dict(gap=gap, angle=norm(angular), goal=goal)
        return torch.tensor(self.out, dtype=torch.float32)
