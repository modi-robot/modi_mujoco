"""Simultaneous two-arm TCP pose tracking. Demonstrator is never called by step()."""
import gymnasium as gym
import mujoco as mj
import numpy as np

from .. import scene_path


def _scene():
    spec = mj.MjSpec.from_file(str(scene_path()))
    for side, color in zip("LR", ([.04, .79, .96], [1., .48, .06])):
        goal = spec.worldbody.add_body(name=side + "_goal", mocap=True)
        goal.add_site(type=mj.mjtGeom.mjGEOM_SPHERE, size=[.032, 0, 0],
                      rgba=[*color, .54])
        # The long axis represents approach. The two tips indicate the finger span.
        for start, end in (([0, 0, -.028], [0, 0, .076]),
                           ([0, -.042, 0], [0, .042, 0]),
                           ([0, -.042, -.022], [0, -.042, .025]),
                           ([0, .042, -.022], [0, .042, .025])):
            goal.add_site(type=mj.mjtGeom.mjGEOM_CAPSULE, size=[.0045, 0, 0],
                          fromto=start + end, rgba=[*color, 1.])
    return spec.compile()


class ReachEnv(gym.Env):
    """The controller only sees proprioception and the relative TCP pose errors."""
    metadata = {"render_modes": ["rgb_array"], "render_fps": 25}
    horizon = 85
    action_scale = .046
    hold_steps = 6

    def __init__(self, render_mode=None, width=960, height=640):
        if render_mode not in (None, "rgb_array"):
            raise ValueError(render_mode)
        self.render_mode = render_mode
        self.width, self.height = width, height
        self._renderer = None
        if min(width, height) < 1:
            raise ValueError("Invalid render dimensions")
        self.model = m = _scene()
        m.vis.global_.offwidth, m.vis.global_.offheight = width, height
        self.data = mj.MjData(m)
        self._fk = mj.MjData(m)
        self.sites = [m.site(side + "_tcp").id for side in "LR"]
        self.drive = np.array([[m.actuator(f"{s}_joint{j}").id for j in range(1, 8)]
                               for s in "LR"])
        joints = m.actuator_trnid[self.drive, 0]
        self.q = m.jnt_qposadr[joints]
        self.v = m.jnt_dofadr[joints]
        self.home = m.key("home").qpos[self.q].copy()
        self.limits = m.jnt_range[joints]
        self.action_space = gym.spaces.Box(-1., 1., (14,), np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (54,), np.float32)

    def _sample_goal(self):
        m, d, fk = self.model, self.data, self._fk
        mj.mj_resetDataKeyframe(m, fk, m.key("home").id)
        # Use FK only during target generation. No target joint angles go to the policy.
        for _ in range(300):
            dq = self.np_random.uniform(-1., 1., (2, 7)) * [.46, .42, .28, .42, .26, .34, .28]
            fk.qpos[self.q] = self.home + dq
            mj.mj_forward(m, fk)
            pos = fk.site_xpos[self.sites]
            diff = np.linalg.norm(pos - d.site_xpos[self.sites], axis=1)
            if (np.all((diff > .13) & (diff < .52)) and np.all(pos[:, 0] > .29)
                    and np.all((pos[:, 2] > .48) & (pos[:, 2] < 1.14))
                    and np.all((pos[:, 1] * [1, -1] > .2) & (np.abs(pos[:, 1]) < .78))
                    and not fk.ncon):
                break
        else:
            raise RuntimeError("Could not sample a separated, reachable pair of TCP targets")
        d.mocap_pos[:] = pos
        self.goal_rot = fk.site_xmat[self.sites].reshape(2, 3, 3).copy()
        for i, rot in enumerate(self.goal_rot):
            mj.mju_mat2Quat(d.mocap_quat[i], rot.ravel())
        mj.mj_forward(m, d)
        self._delta()
        self.hold = 0

    def _delta(self):
        d = self.data
        self.dp = d.mocap_pos - d.site_xpos[self.sites]
        rel = self.goal_rot @ d.site_xmat[self.sites].reshape(2, 3, 3).transpose(0, 2, 1)
        self.dr = np.empty((2, 3))
        quat = np.empty(4)
        for i in range(2):
            mj.mju_mat2Quat(quat, rel[i].ravel())
            mj.mju_quat2Vel(self.dr[i], quat, 1.)
        self.pos_err = np.linalg.norm(self.dp, axis=1)
        self.rot_err = np.linalg.norm(self.dr, axis=1)

    def _obs(self):
        d = self.data
        # Share the network across arms. A reflection flips axial and polar vectors differently.
        sign = np.array([[1.], [-1.]])
        return np.column_stack(((d.qpos[self.q] - self.home) * sign * 2.,
                                d.qvel[self.v] * sign * .45,
                                (d.ctrl[self.drive] - d.qpos[self.q]) * sign * 12.,
                                self.dp * [[1, 1, 1], [1, -1, 1]] * 4.,
                                self.dr * [[1, 1, 1], [-1, 1, -1]] * 1.5)).ravel().astype(np.float32)

    def _info(self):
        return {"is_success": self.completed == self.targets,
                "targets_reached": self.completed, "position_error": float(self.pos_err.max()),
                "orientation_error": float(self.rot_err.max()),
                "left_m": float(self.pos_err[0]), "right_m": float(self.pos_err[1]),
                "hold_steps": self.hold, "collision": bool(self.data.ncon)}

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.targets = int((options or {}).get("targets", 1))
        if not 1 <= self.targets <= 30:
            raise ValueError("targets must be in 1..30")
        self.completed = self.steps = 0
        mj.mj_resetDataKeyframe(self.model, self.data, self.model.key("home").id)
        mj.mj_forward(self.model, self.data)
        self._sample_goal()
        return self._obs(), self._info()

    def expert_action(self):
        """Data collection only. Damped differential IK from observed pose error."""
        out = np.empty((2, 7))
        jac = np.empty((6, self.model.nv))
        for arm, site in enumerate(self.sites):
            mj.mj_jacSite(self.model, self.data, jac[:3], jac[3:], site)
            j = jac[:, self.v[arm]].copy()
            j[3:] *= .27
            error = np.r_[self.dp[arm], self.dr[arm] * .27]
            dq = j.T @ np.linalg.solve(j @ j.T + .045**2 * np.eye(6), error)
            out[arm] = .22 * dq / self.action_scale
            out[arm] /= max(1., np.max(np.abs(out[arm])) / .82)
        return out.ravel().astype(np.float32)

    def step(self, action):
        a = np.asarray(action)
        if a.shape != (14,) or not np.isfinite(a).all():
            raise ValueError("Expected 14 finite arm increments")
        a = np.clip(a, -1., 1.).reshape(2, 7)
        d, m = self.data, self.model
        prev = self.pos_err + .2 * self.rot_err
        ctrl = d.ctrl[self.drive] + a * self.action_scale
        d.ctrl[self.drive] = np.clip(ctrl, self.limits[:, :, 0], self.limits[:, :, 1])
        mj.mj_step(m, d, nstep=40)
        mj.mj_forward(m, d)
        self.steps += 1
        self._delta()
        ready = np.all(self.pos_err < .05) and np.all(self.rot_err < .2)
        self.hold = self.hold + 1 if ready and not d.ncon else 0
        cost = self.pos_err + .2 * self.rot_err
        reward = (12. * (prev - cost).sum() + .3 * np.exp(-12. * cost).mean()
                  + float(ready) - .025 * np.square(a).mean() - .04)
        if self.hold >= self.hold_steps:
            reward += 8.
            self.completed += 1
            if self.completed < self.targets:
                self._sample_goal()
        if d.ncon:
            reward -= 8.
        terminated = bool(self.completed == self.targets or d.ncon)
        timeout = self.steps >= self.horizon * self.targets and not terminated
        return self._obs(), float(reward), terminated, timeout, self._info()

    def camera(self):
        cam = mj.MjvCamera()
        mj.mjv_defaultFreeCamera(self.model, cam)
        cam.lookat[:] = [.26, 0, .60]
        cam.azimuth, cam.elevation, cam.distance = 168, -21, 2.42
        return cam

    def render(self):
        if self.render_mode == "rgb_array":
            if self._renderer is None:
                self._renderer = mj.Renderer(self.model, height=self.height, width=self.width)
            self._renderer.update_scene(self.data, camera=self.camera())
            return self._renderer.render()

    def close(self):
        if self._renderer:
            self._renderer.close()
            self._renderer = None
