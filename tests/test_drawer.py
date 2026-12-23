"""The Gymnasium adapter must preserve the joint-level HIL physics."""
from importlib.util import find_spec
import os
import unittest
from unittest.mock import patch

import numpy as np

if find_spec("gymnasium") is None:
    raise unittest.SkipTest("Install Gymnasium to test Drawer")

from coarm7_mujoco.benchmarks.drawer import DrawerEnv


class TestDrawer(unittest.TestCase):
    def setUp(self):
        self.env = DrawerEnv()
        self.addCleanup(self.env.close)

    def test_seeded_observation_and_passive_slide(self):
        env = self.env
        obs, info = env.reset(seed=81140)
        self.assertEqual(obs.shape, (38,))
        self.assertTrue(env.observation_space.contains(obs))
        self.assertEqual(env.action_space.shape, (8,))
        self.assertEqual(env.horizon, 350)
        self.assertEqual(env.metadata["render_fps"], 50)
        self.assertNotIn(env.model.joint("slide").id, env.model.actuator_trnid[:, 0])
        self.assertGreater(info["position_error"], .13)
        self.assertFalse(info["is_success"])
        nxt, _ = env.reset(seed=81141)
        self.assertFalse(np.array_equal(obs, nxt))
        same, again = env.reset(seed=81140)
        np.testing.assert_array_equal(same, obs)
        self.assertEqual(again, info)
        with self.assertRaises(ValueError):
            env.step(np.full(8, np.nan))

    def test_teacher_collects_with_bilateral_contacts(self):
        env = self.env
        env.reset(seed=81140)
        parked = env.data.ctrl[8:].copy()
        for _ in range(env.horizon):
            q = env.data.qpos.copy()
            cmd = env.data.ctrl.copy()
            action = env.expert_action()
            self.assertTrue(env.action_space.contains(action))
            np.testing.assert_array_equal(env.data.qpos, q)
            np.testing.assert_array_equal(env.data.ctrl, cmd)
            obs, reward, done, truncated, info = env.step(action)
            np.testing.assert_array_equal(parked, env.data.ctrl[8:])
            np.testing.assert_array_equal(obs[-8:], action)
            self.assertTrue(np.isfinite(reward))
            if done or truncated:
                break
        self.assertTrue(done and not truncated and info["is_success"])
        self.assertTrue(info["success"])
        self.assertFalse(info["collision"])
        self.assertGreater(info["bilateral_mm"], 130.)
        self.assertGreater(info["open_mm"], 150.)
        self.assertGreaterEqual(info["stable_s"], .30)
        self.assertEqual(info["position_error"], 0.)

    def test_no_expert_in_policy_step_and_time_limit(self):
        env = self.env
        env.reset(seed=7)
        with patch.object(env._task, "expert", side_effect=AssertionError("teacher called")):
            for step in range(env.horizon):
                _, _, done, timeout, info = env.step(np.zeros(8))
                self.assertFalse(done or info["is_success"])
                self.assertEqual(timeout, step == env.horizon - 1)

    @unittest.skipUnless(os.getenv("DISPLAY") or os.getenv("MUJOCO_GL") in ("egl", "osmesa"),
                         "No OpenGL backend selected")
    def test_rgb_render(self):
        env = DrawerEnv(render_mode="rgb_array", width=480, height=320)
        self.addCleanup(env.close)
        env.reset(seed=20)
        frame = env.render()
        self.assertEqual(frame.shape, (320, 480, 3))
        self.assertEqual(frame.dtype, np.uint8)
        self.assertEqual(env.data.time, 0.)


if __name__ == "__main__":
    unittest.main()
