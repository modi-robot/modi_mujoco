"""Gymnasium adapter for the unchanged eight-motor joint_hil drawer task."""
import builtins
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import gymnasium as gym
import mujoco as mj
import numpy as np

from ..showcase import rig


def _load_local(name, filename, **siblings):
    """Resolve the two legacy scripts' sibling imports only inside those files.

    Their source digests are part of saved HIL checkpoints. Keep both files
    byte-identical, without adding generic 'drawer' or 'rig' modules to the
    user's import path. All filenames and dependencies are fixed below.
    """
    path = Path(__file__).resolve().parents[1] / filename
    spec = spec_from_file_location(f"{__package__}.{name}", path)
    module = module_from_spec(spec)

    def local_import(name, globals=None, locals=None, fromlist=(), level=0):
        if level == 0 and name in siblings:
            return siblings[name]
        return builtins.__import__(name, globals, locals, fromlist, level)

    module.__builtins__ = dict(vars(builtins), __import__=local_import)
    spec.loader.exec_module(module)
    return module


_cabinet = _load_local("_cabinet", "showcase/drawer.py", rig=rig)
_Task = _load_local("_joint_drawer", "joint_hil/j_drawer.py", rig=rig, drawer=_cabinet).Task


class DrawerEnv(gym.Env):
    """Pull, release and clear a passive drawer with the left arm.

    The policy receives 38 values: positions, velocities, normalized servo
    errors, two projected wrist-camera markers (u, v, visible), last action.
    Action is 7 joint and 1 gripper increments. The right arm stays parked.
    position_error is the remaining drawer opening to 150 mm, in metres.
    Success additionally requires bilateral pulling, release and settling.
    """
    dt, horizon = _Task.dt, _Task.horizon
    metadata = {"render_modes": ["rgb_array"], "render_fps": round(1. / dt)}

    def __init__(self, render_mode=None, width=960, height=640):
        super().__init__()
        if render_mode not in (None, "rgb_array"):
            raise ValueError("Expected render_mode None or rgb_array")
        if width < 1 or height < 1:
            raise ValueError("Expected positive image dimensions")
        self.render_mode, self.width, self.height = render_mode, width, height
        self.arm = "left"
        self._renderer = None
        self._task = task = _Task()
        self.model, self.data = task.m, task.d
        # Avoid shadow-map aliasing on the cabinet lid under software OpenGL.
        self.model.light_castshadow[:] = False
        self.model.mat_reflectance[self.model.material("groundplane").id] = .14
        self.action_space = gym.spaces.Box(-1., 1., (task.dim,), np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (38,), np.float32)

    def _info(self, original):
        return dict(original, arm=self.arm, is_success=bool(original["success"]),
                    position_error=max(0., .150 - float(self.data.qpos[-1])))

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if (options or {}).get("arm", "left") != "left":
            raise ValueError("The joint-level drawer task uses the left arm")
        if seed is None:
            seed = int(self.np_random.integers(0, 2**32))
        obs = self._task.reset(seed)
        info = dict(success=False, stage=0, open_mm=round(self._task.start_slide*1000, 2),
                    bilateral_mm=0., peak_N=0., contact_N=[0., 0.], collision=False,
                    depth_mm=0., stable_s=0.)
        return obs, self._info(info)

    def step(self, action):
        action = np.asarray(action, dtype=float)
        if action.shape != self.action_space.shape or not np.isfinite(action).all():
            raise ValueError("Expected eight finite normalized actions")
        task = self._task
        obs, reward, done, original = task.step(action)
        # The legacy API combines time limit, success and physics failure.
        # Preserve the failure reason even when it occurs on the last frame.
        failed = task.bad or task.depth > .0015 or task.peak > 65.
        truncated = bool(done and task.steps >= self.horizon and not original["success"] and not failed)
        return obs, reward, bool(done and not truncated), truncated, self._info(original)

    def expert_action(self):
        """For offline demonstration collection only. Uses privileged geometry."""
        return self._task.expert()

    def camera(self):
        view = mj.MjvCamera()
        az, el, distance, lookat = self._task.camera
        view.azimuth, view.elevation, view.distance = az, el, distance
        view.lookat[:] = lookat
        return view

    def render(self):
        if self.render_mode is None:
            return None
        if self._renderer is None:
            self.model.vis.global_.offwidth = self.width
            self.model.vis.global_.offheight = self.height
            self._renderer = mj.Renderer(self.model, height=self.height, width=self.width)
        self._renderer.update_scene(self.data, camera=self.camera())
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
