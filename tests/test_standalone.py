"""Run after installing the wheel. No ROS, training dependencies or display."""
import json
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from coarm7_mujoco import CoArm7, scene_path


class StandaloneTest(unittest.TestCase):
    def setUp(self):
        self.sim = CoArm7(scene_path())

    def test_home_and_meshes(self):
        model = self.sim.model
        self.assertEqual((model.njnt, model.nu, model.neq, model.nmesh), (26, 16, 10, 45))
        start = self.sim.data.qpos.copy()
        self.sim.step(1000)
        self.assertEqual(self.sim.data.ncon, 0)
        np.testing.assert_allclose(self.sim.data.qpos, start, atol=1e-9)

    def test_command_validation_and_grippers(self):
        sim = self.sim
        home = sim.data.ctrl.copy()
        self.assertFalse(sim.command(sim.drives[:-1], home[:-1]))
        self.assertFalse(sim.command([sim.drives[0]] * 16, home))
        self.assertFalse(sim.command(sim.drives, [np.nan] * 16))
        np.testing.assert_array_equal(sim.data.ctrl, home)
        target = home.copy()
        grippers = ["L_4C2_r_1_joint", "R_4C2_r_1_joint"]
        for name in grippers:
            target[sim.drives.index(name)] = .4
        self.assertTrue(sim.command(sim.drives[::-1], target[::-1]))
        sim.step(1000)
        for name in grippers:
            self.assertAlmostEqual(sim.data.joint(name).qpos[0], .4, places=3)
        self.assertTrue(sim.command(sim.drives, np.full(16, 100.)))
        np.testing.assert_allclose(sim.data.ctrl, sim.limits[:, 1])

    def test_headless_cli_away_from_sources(self):
        with tempfile.TemporaryDirectory() as cwd:
            args = [sys.executable, "-m", "coarm7_mujoco.cli", "--headless", "--steps"]
            report = json.loads(subprocess.check_output([*args, "100"], cwd=cwd))
            self.assertEqual(report["steps"], 100)
            self.assertEqual(report["actuators"], 16)
            self.assertAlmostEqual(report["seconds"], 100 * self.sim.model.opt.timestep)
            invalid = subprocess.run([*args, "0"], cwd=cwd, capture_output=True)
            self.assertEqual(invalid.returncode, 2)


if __name__ == "__main__":
    unittest.main()
