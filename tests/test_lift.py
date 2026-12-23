"""Physics and Gymnasium contract tests. Expert trials are not policy scores."""
from importlib.util import find_spec
import os
import unittest
from unittest.mock import patch

import mujoco as mj
import numpy as np

if find_spec("gymnasium") is None:
    raise unittest.SkipTest("Install Gymnasium to test Cube Lift")

from coarm7_mujoco.benchmarks.lift import LiftEnv


class TestLift(unittest.TestCase):
    def setUp(self):
        self.env = LiftEnv()
        self.addCleanup(self.env.close)

    def test_seed_goal_and_controls(self):
        env = self.env
        first, initial = env.reset(seed=8)
        self.assertTrue(env.observation_space.contains(first))
        self.assertEqual(first.shape, (60,))
        self.assertEqual(env.action_space.shape, (16,))
        self.assertEqual(env.model.nu, 16)
        self.assertEqual(env.model.joint("cube_free").type[0], mj.mjtJoint.mjJNT_FREE)
        self.assertFalse(np.any(env.model.eq_type == mj.mjtEq.mjEQ_WELD))
        np.testing.assert_allclose(env.data.site("target").xpos, env.goal)
        p = env.goal.copy()
        env.reset(seed=9)
        self.assertFalse(np.allclose(env.goal, p))
        np.testing.assert_allclose(env.data.site("target").xpos, env.goal)
        again, info = env.reset(seed=8)
        np.testing.assert_array_equal(again, first)
        self.assertEqual(initial, info)
        before = env.data.ctrl.copy()
        with self.assertRaises(ValueError):
            env.step(np.full(16, np.nan))
        with self.assertRaises(ValueError):
            env.step(np.zeros(8))
        np.testing.assert_array_equal(env.data.ctrl, before)
        env.step(np.ones(16, dtype=np.float32))
        self.assertTrue((env.data.ctrl > before).all())

    def test_expert_left_and_right_with_actual_contacts(self):
        for arm, seed in [("left", 4), ("right", 19)]:
            with self.subTest(arm=arm):
                env = self.env
                env.reset(seed=seed, options={"arm": arm})
                for step in range(env.horizon):
                    state = np.concatenate((env.data.qpos, env.data.qvel, env.data.ctrl))
                    action = env.expert_action()
                    self.assertTrue(env.action_space.contains(action))
                    np.testing.assert_array_equal(
                        np.concatenate((env.data.qpos, env.data.qvel, env.data.ctrl)), state)
                    obs, reward, done, timeout, info = env.step(action)
                    self.assertTrue(env.observation_space.contains(obs))
                    self.assertTrue(np.isfinite(reward))
                    if done or timeout:
                        break
                self.assertTrue(done and info["is_success"])
                self.assertFalse(timeout or info["collision"] or info["table_contact"])
                self.assertEqual(info["arm"], arm)
                self.assertTrue(info["grasped"])
                self.assertGreaterEqual(info["stable_steps"], 6)
                self.assertLess(info["position_error"], .025)
                self.assertLess(info["tcp_distance"], .060)
                self.assertGreater(info["lift_height"], .075)
                self.assertAlmostEqual(env.data.time, (step + 1) * env.dt)
                self.assertTrue((obs[-2:] == 1).all())

    def test_no_automatic_motion_or_expert(self):
        env = LiftEnv(horizon=10)
        self.addCleanup(env.close)
        env.reset(seed=24)
        initial = env.data.ctrl.copy()
        with patch.object(env, "expert_action", side_effect=AssertionError("teacher called")), \
             patch.object(env, "_ik", side_effect=AssertionError("automatic IK")):
            for i in range(env.horizon):
                _, reward, done, timeout, info = env.step(np.zeros(16))
                self.assertFalse(done or info["grasped"] or info["is_success"])
                self.assertEqual(timeout, i == env.horizon-1)
                self.assertLess(reward, 0.)
        np.testing.assert_array_equal(env.data.ctrl, initial)

    def test_flying_cube_does_not_count(self):
        env = self.env
        env.reset(seed=6, options={"arm": "right"})
        # A synthetic initial condition, not an action. Move the target and
        # free cube away from both hands, then let gravity act for 40 ms.
        env.goal[:] = [.45, 0., .65]
        env.data.joint("cube_free").qpos[:3] = env.goal
        mj.mj_forward(env.model, env.data)
        env._measure()
        _, reward, _, _, info = env.step(np.zeros(16))
        self.assertGreater(info["lift_height"], .075)
        self.assertLess(info["position_error"], .025)
        self.assertFalse(info["grasped"] or info["is_success"])
        self.assertEqual(info["stable_steps"], 0)
        self.assertLess(reward, 0.)

    @unittest.skipUnless(os.getenv("DISPLAY") or os.getenv("MUJOCO_GL") in ("egl", "osmesa"),
                         "No OpenGL backend selected")
    def test_native_rgb_render(self):
        env = LiftEnv(render_mode="rgb_array", width=480, height=320)
        self.addCleanup(env.close)
        env.reset(seed=16)
        rgb = env.render()
        self.assertEqual(rgb.shape, (320, 480, 3))
        self.assertEqual(rgb.dtype, np.uint8)
        self.assertGreater(float(rgb.std()), 5.)
        self.assertEqual(env.data.time, 0.)
        env.close()


if __name__ == "__main__":
    unittest.main()
