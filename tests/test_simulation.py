"""Standalone acceptance checks. No ROS installation or source tree needed."""

import unittest

import mujoco as mj
import numpy as np

from modi_mujoco.coarm7 import JointResolver, bimanual_xml, pedestal_xml
from modi_mujoco.coarm7.launch import initialize_pose


class Simulation(unittest.TestCase):
    def test_scenes(self):
        for path in (pedestal_xml(), pedestal_xml(effort=True), bimanual_xml()):
            model = mj.MjModel.from_xml_path(path)
            data = mj.MjData(model)
            self.assertEqual((model.nq, model.nv, model.nu, model.neq), (26, 26, 16, 10))
            self.assertEqual(model.ncam, 2 if path == bimanual_xml() else 4)
            for pose in ("home", "ready"):
                with self.subTest(path=path, pose=pose):
                    initialize_pose(model, data, pose)
                    self.assertEqual(data.ncon, 0)
                    for side, prefix in (("left", "L"), ("right", "R")):
                        np.testing.assert_allclose(
                            data.site(side + "_ee_control_point").xpos,
                            data.body(prefix + "_4C2_ee_link_4").xpos,
                        )
                    start = data.qpos.copy()
                    mj.mj_step(model, data, nstep=5000)
                    self.assertFalse(data.warning.number.any())
                    self.assertTrue(np.isfinite(data.qpos).all())
                    if path == pedestal_xml(effort=True):
                        self.assertGreater(np.linalg.norm(data.qpos - start), 0.1)
                    else:
                        np.testing.assert_allclose(data.qpos, start, atol=1e-8)
                        self.assertEqual(data.ncon, 0)
            with self.assertRaises(ValueError):
                initialize_pose(model, data, "unknown")

    def test_effort(self):
        model = mj.MjModel.from_xml_path(pedestal_xml(effort=True))
        data = mj.MjData(model)
        initialize_pose(model, data)
        self.assertFalse(model.body_gravcomp.any())
        self.assertFalse(data.ctrl.any())
        data.actuator("L_joint1").ctrl[0] = 20
        data.actuator("R_joint4").ctrl[0] = -2
        data.actuator("L_4C2_r_1_joint").ctrl[0] = 0.1
        mj.mj_forward(model, data)
        self.assertAlmostEqual(data.actuator("L_joint1").force[0], 9.9)
        self.assertAlmostEqual(data.actuator("R_joint4").force[0], -2)
        self.assertAlmostEqual(data.actuator("L_4C2_r_1_joint").force[0], 1)

    def test_resolver(self):
        model = mj.MjModel.from_xml_path(bimanual_xml())
        data = mj.MjData(model)
        resolver = JointResolver(model)
        values = np.arange(16) * 0.01
        resolver.set_qpos(data.qpos, values)
        resolver.set_ctrl(data.ctrl, values)
        np.testing.assert_allclose(resolver.get_driver(data.qpos), values)
        np.testing.assert_allclose(data.ctrl, values)
        for side, index in (("L", 7), ("R", 15)):
            for finger in ("l", "r"):
                for joint in (1, 2, 3):
                    self.assertEqual(
                        data.joint(f"{side}_4C2_{finger}_{joint}_joint").qpos[0], values[index]
                    )
        resolver.set_ctrl(data.ctrl, np.zeros(8), "right")
        np.testing.assert_allclose(data.ctrl[:8], values[:8])
        self.assertFalse(data.ctrl[8:].any())
        with self.assertRaises(ValueError):
            resolver.set_ctrl(data.ctrl, [0] * 7, "left")
        with self.assertRaises(ValueError):
            resolver.set_ctrl(data.ctrl, [np.nan] * 16)

    def test_grasp(self):
        for sign, side in [(1, "L"), (-1, "R")]:
            with self.subTest(side=side):
                self.lift(sign, side)

    def lift(self, sign, side):
        # Rest a 50 mm free cube on a support between the open fingers.
        spec = mj.MjSpec.from_file(pedestal_xml())
        spec.worldbody.add_geom(
            type=mj.mjtGeom.mjGEOM_BOX, size=[0.09, 0.09, 0.02], pos=[0.35, sign * 0.325, 0.579]
        )
        pos = [0.35, sign * 0.325, 0.624]
        cube = spec.worldbody.add_body(name="cube", pos=pos)
        cube.add_freejoint()
        cube.add_geom(
            name="block", type=mj.mjtGeom.mjGEOM_BOX, size=[0.025] * 3, friction=[1.2, 0.008, 0.0001]
        )
        cube.mass = 0.06
        cube.inertia[:] = 0.000025
        cube.explicitinertial = True
        m = spec.compile()
        d = mj.MjData(m)
        initialize_pose(m, d)
        d.qpos[-7:] = [*pos, 1, 0, 0, 0]
        # Mirrored downward wrist pose. Only ctrl changes after initialization.
        q = sign * np.array(
            [-0.78016023, -1.61142095, 1.97850592, -1.41273284, 0.39943137, -0.86451988, 0.63475684]
        )
        for j, v in enumerate(q, 1):
            name = f"{side}_joint{j}"
            d.joint(name).qpos[0] = d.actuator(name).ctrl[0] = v
        mj.mj_forward(m, d)
        self.assertEqual(d.ncon, 0)
        d.actuator(side + "_4C2_r_1_joint").ctrl[0] = 0.85536
        for i in range(2000):
            d.actuator(side + "_joint1").ctrl[0] = q[0] - sign * 0.22 * min(1, max(0, (i - 600) / 900))
            mj.mj_step(m, d)
            if i >= 1600:
                self.assertGreater(d.body("cube").xpos[2], pos[2] + 0.07)
        contacts = {m.geom(g).name for c in d.contact for g in c.geom}
        self.assertEqual(contacts, {"block", f"{side}_4C2_l_3", f"{side}_4C2_r_3"})
        self.assertFalse(d.warning.number.any())
        d.actuator(side + "_4C2_r_1_joint").ctrl[0] = 0
        mj.mj_step(m, d, nstep=700)
        self.assertLess(d.body("cube").xpos[2], pos[2] + 0.01)
