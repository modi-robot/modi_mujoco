"""MuJoCo 物理模型。控制量使用弧度，反馈始终来自积分后的关节状态。"""
from pathlib import Path

import mujoco
import numpy as np


class CoArm7:
    def __init__(self, scene: Path):
        self.model = m = mujoco.MjModel.from_xml_path(str(scene.resolve()))
        self.data = d = mujoco.MjData(m)
        self.joints = [m.joint(i).name for i in range(m.njnt)]
        self.drives = [m.actuator(i).name for i in range(m.nu)]
        if (m.nu != 16 or m.njnt != 26 or m.nq != 26 or m.nv != 26 or
                any(m.actuator_trnid[i, 0] != m.joint(name).id
                    for i, name in enumerate(self.drives))):
            raise ValueError('Expected 16 named joint drives and 26 scalar joints')
        self.q_indices = m.jnt_qposadr[m.actuator_trnid[:, 0]]
        self.limits = m.jnt_range[m.actuator_trnid[:, 0]]
        self.names = set(self.drives)
        mujoco.mj_resetDataKeyframe(m, d, m.key('home').id)
        mujoco.mj_forward(m, d)

    def command(self, names, positions):
        """整帧验证后一次写入。拒绝部分帧、重名、无穷大和 NaN。"""
        if len(names) != self.model.nu or len(positions) != len(names) or set(names) != self.names:
            return False
        by_name = dict(zip(names, positions))
        target = np.array([by_name[n] for n in self.drives])
        if not np.isfinite(target).all():
            return False
        self.data.ctrl[:] = np.clip(target, self.limits[:, 0], self.limits[:, 1])
        return True

    def hold(self):
        self.data.ctrl[:] = np.clip(self.data.qpos[self.q_indices],
                                    self.limits[:, 0], self.limits[:, 1])

    def step(self, n):
        mujoco.mj_step(self.model, self.data, nstep=n)

    def feedback(self):
        return (self.data.qpos[self.model.jnt_qposadr].tolist(),
                self.data.qvel[self.model.jnt_dofadr].tolist())
