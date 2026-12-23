"""Exercise a sequence of pose targets without permitting scripted policy control."""
from importlib.util import find_spec
import unittest
from unittest.mock import patch

import numpy as np

if find_spec("gymnasium") is None:
    raise unittest.SkipTest("Install Gymnasium to test Reach")

import gymnasium as gym
from coarm7_mujoco.benchmarks import REACH, register


class ReachTests(unittest.TestCase):
    def setUp(self):
        register()
        self.env = gym.make(REACH).unwrapped
        self.addCleanup(self.env.close)

    def test_goals(self):
        e = self.env
        first, info = e.reset(seed=106)
        self.assertGreater(min(info["left_m"], info["right_m"]), .13)
        self.assertEqual(first.shape, (54,))
        self.assertEqual(e.action_space.shape, (14,))
        x, _ = e.reset(seed=107)
        self.assertFalse(np.allclose(first, x))
        np.testing.assert_array_equal(first, e.reset(seed=106)[0])
        self.assertEqual(e.model.nmocap, 2)

    def test_execution_is_independent(self):
        e = self.env
        e.reset(seed=36)
        start = e.data.ctrl.copy()
        with patch.object(e, "expert_action", side_effect=AssertionError("teacher was called")):
            for _ in range(e.horizon):
                _, _, term, timeout, info = e.step(np.zeros(14))
                self.assertFalse(term or info["is_success"])
        self.assertTrue(timeout)
        np.testing.assert_array_equal(e.data.ctrl, start)
        with self.assertRaises(ValueError):
            e.step(np.full(14, np.nan))
        with self.assertRaises(ValueError):
            e.step(np.zeros(16))

    def test_measured_both_sides_and_pose(self):
        e = self.env
        e.reset(seed=50, options={"targets": 3})
        for i in range(e.horizon * 3):
            q = e.data.qpos.copy()
            a = e.expert_action()
            np.testing.assert_array_equal(e.data.qpos, q)
            _, _, done, timeout, result = e.step(a)
            if done or timeout:
                break
        self.assertTrue(result["is_success"] and not result["collision"])
        self.assertEqual(result["targets_reached"], 3)
        self.assertLess(result["position_error"], .05)
        self.assertLess(result["orientation_error"], .2)
        self.assertEqual(result["hold_steps"], 6)
        self.assertAlmostEqual(e.data.time, (i + 1) * .04)

    def test_one_arm_never_suffices(self):
        e = self.env
        e.reset(seed=58)
        for _ in range(32):
            a = e.expert_action()
            a[7:] = 0.
            _, _, _, _, result = e.step(a)
        self.assertLess(result["left_m"], .05)
        self.assertGreater(result["right_m"], .13)
        self.assertFalse(result["is_success"])
