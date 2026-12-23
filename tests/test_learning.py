"""Tests with a small CPU budget and no graphics requirements."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

if find_spec("torch") is None or find_spec("gymnasium") is None:
    raise unittest.SkipTest("Install the rl extra")

import numpy as np
import torch

from coarm7_mujoco.benchmarks import REACH, LIFT
from coarm7_mujoco.benchmarks.cli import main
from coarm7_mujoco.benchmarks.learning import load
from coarm7_mujoco.benchmarks.reach import ReachEnv
from coarm7_mujoco.benchmarks.train import advantages


class LearningTest(unittest.TestCase):
    def test_terminal_vs_time_limit(self):
        values = torch.zeros(3, 1)
        done = torch.tensor([[True], [False], [False]])
        timeout = torch.tensor([[False], [True], [False]])
        gae = advantages(torch.ones(3, 1), values, values+4., done, timeout, .5, 1.)
        self.assertEqual(gae[:, 0].tolist(), [1., 3., 3.])

    def test_train_reload_no_teacher(self):
        with TemporaryDirectory() as out, patch.object(
                ReachEnv, "expert_action", side_effect=AssertionError("unexpected teacher")):
            main(["train", "--task", "reach", "--demos", "0", "--iterations", "1",
                  "--num_envs", "2", "--horizon", "8", "--out", out])
            path = Path(out) / "latest.pt"
            agent, header = load(path, REACH, (54, 14))
            initial, _ = load(Path(out) / "initial.pt", REACH, (54, 14))
            self.assertEqual(header["steps"], 16)
            self.assertTrue(any(not torch.equal(p, q) for p, q in zip(
                agent.actor.parameters(), initial.actor.parameters())))
            self.assertTrue(np.isfinite(agent.predict(np.zeros(54))).all())
            with self.assertRaises(ValueError):
                load(path, LIFT, (60, 16))
            main(["eval", "--task", REACH, "--checkpoint", str(path), "--episodes", "1"])
