"""The simulation adapter can be tested without importing ROS."""

import unittest
from types import SimpleNamespace

import numpy as np

from modi_mujoco.coarm7 import scenes
from modi_mujoco.coarm7.ros_bridge import ArmSimulation


class TestBridge(unittest.TestCase):
    def test_commands_and_state(self):
        for name, mode in (("cell/articulated", "position"), ("effort", "torque")):
            sim = ArmSimulation(scenes()[name])
            self.assertEqual(sim.mode, mode)
            original = sim.data.ctrl.copy()
            for args in ([1], [np.nan] * 7, [np.inf] * 7):
                with self.assertRaises(ValueError):
                    sim.command("left", args)
            np.testing.assert_array_equal(sim.data.ctrl, original)
            sim.command("right", [120] * 7)
            sim.command("left_gripper", [1])
            sim.command("right_gripper", [-0.1])
            np.testing.assert_allclose(sim.data.ctrl[:7], original[:7])
            np.testing.assert_allclose(sim.data.ctrl[8:15], sim.model.actuator_ctrlrange[8:15, 1])
            np.testing.assert_allclose(sim.data.ctrl[[7, 15]], [0.85536, 0])
            msg = sim.joint_state(SimpleNamespace(header=SimpleNamespace()), 10)
            self.assertEqual(msg.header.stamp, 10)
            self.assertEqual(len(msg.name), 26)
            self.assertNotIn("drawer_slide", msg.name)
            self.assertEqual(msg.position[1], -0.5)
