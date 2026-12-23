"""Source task smoke tests with MuJoCo and NumPy only, without a learner."""
from importlib import import_module
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DIRECTORIES = [str(ROOT / name) for name in ("line", "showcase", "joint_hil")]


class TaskScenes(unittest.TestCase):
    def test_conveyor(self):
        with patch.object(sys, "path", DIRECTORIES + sys.path):
            from model import build
            from bridge_reset import make_bridge_bank

            model = build()
            self.assertEqual((model.nq, model.nv, model.nu), (34, 33, 16))
            arms, centres, sensors = make_bridge_bank(model, count=3)
            self.assertEqual(arms.shape, (3, 2, 7))
            for values in (arms, centres, sensors):
                self.assertTrue(np.isfinite(values).all())

    def test_free_and_joint_actions(self):
        tasks = {"sorter": 8, "drawer": 3, "balance": 2,
                 "j_sorter": 16, "j_drawer": 8, "j_balance": 16}
        with patch.object(sys, "path", DIRECTORIES + sys.path):
            for name, size in tasks.items():
                with self.subTest(task=name):
                    env = import_module(name).Task()
                    obs = env.reset(81140)
                    with patch.object(env, "expert", side_effect=AssertionError("Expert invoked")):
                        nxt, reward, _, _ = env.step(np.zeros(size))
                    self.assertEqual(nxt.shape, obs.shape)
                    self.assertTrue(np.isfinite(nxt).all())
                    self.assertTrue(np.isfinite(reward))
                    self.assertAlmostEqual(env.d.time, env.dt)


if __name__ == "__main__":
    unittest.main()
