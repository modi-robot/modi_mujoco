"""Validate the stationary world, robot workspace and dynamic fixtures."""

import unittest
from itertools import pairwise

import mujoco as mj
import numpy as np

from modi_mujoco.coarm7 import scenes
from modi_mujoco.coarm7.launch import configure_cell, initialize_pose

# TCP approach points relative to the named fixture or moving body.
# The TCP is beyond the centre of the finger pads. Tool waypoints include
# the half-length of the stick and the block, measured along world X.
TARGETS = {
    "demo": {"cube": ("orange_cube", 0, 0.008), "drop": ("black_frame", 0, 0.09)},
    "articulated": {"drawer": ("drawer_handle", 0, 0.01), "door": ("door_handle", 0, 0.01)},
    "balance": {"plate": ("plate", -0.062, 0.064)},
    "bottle": {"cap": ("cap_grip", 0, 0.009)},
    "catch": {"catch_ready": ("ball", 0, 0)},
    "move_puck": {
        "puck": ("puck", 0, 0.011),
        "goal_a": ("goal_a", 0, 0.038),
        "goal_b": ("goal_b", 0, 0.038),
    },
    "peg_socket": {"peg": ("peg", 0, 0.019), "insert": ("socket", 0, 0.125)},
    "throw": {"throw_ready": ("ball_orange", 0, 0.01)},
    "throw_multi": {s: ("ball_" + s, 0, 0.01) for s in ("orange", "red", "green", "blue", "purple")},
    "tool": {
        "stick": ("stick", 0, 0.012),
        "push": ("block", -0.21, 0.015),
        "finish": ("goal", -0.21, 0.037),
    },
    "valve": {"valve": ("valve_grip", 0, 0.015)},
}
TARGETS["throw_multi"].update(TARGETS["throw"])


class TestTasks(unittest.TestCase):
    def test_workspace(self):
        entries = scenes()
        self.assertEqual(sum(k.startswith("cell/") for k in entries), 7)
        self.assertEqual(sum(k.startswith("pedestal/") for k in entries), 10)
        for scene, path in entries.items():
            if "/" not in scene and scene != "cell":
                continue
            with self.subTest(scene=scene):
                m = mj.MjModel.from_xml_path(path)
                configure_cell(m, walls=True)
                d = mj.MjData(m)
                self.assertEqual(m.nu, 16)
                labels = {m.key(i).name for i in range(m.nkey)}
                for label in ("home", "ready"):
                    initialize_pose(m, d, label)
                    self.assertGreaterEqual(min(d.contact.dist, default=0), -1e-6)
                    start = d.qpos[:26].copy()
                    mj.mj_step(m, d, nstep=1000)
                    np.testing.assert_allclose(start, d.qpos[:26], atol=1e-6)
                    self.assertLess(max(abs(d.qvel)), 0.05)
                    self.assertGreater(min(d.contact.dist, default=0), -0.001)
                    self.assertFalse(d.warning.number.any())
                if scene == "cell":
                    self.assertEqual(m.geom("cell_left").contype[0], 1)
                    continue
                for label, (obj, dx, dz) in TARGETS[scene.split("/")[1]].items():
                    with self.subTest(target=label):
                        via = "via_" + label
                        route = ["home"] + ([via] if via in labels else []) + [label]
                        for start, stop in pairwise(route):
                            self.check_segment(m, d, start, stop)
                        initialize_pose(m, d, label)
                        if label == "catch_ready":
                            mj.mj_step(m, d, nstep=300)
                            mj.mj_forward(m, d)
                        target = (
                            d.geom(obj) if obj.endswith(("_handle", "_grip")) else d.body(obj)
                        ).xpos
                        side = "left" if target[1] > 0 else "right"
                        tcp = d.site(side + "_ee_control_point").xpos
                        self.assertLess(np.linalg.norm(tcp - target - [dx, 0, dz]), 0.0001)
                        # Test the keyframe under gravity and servo feedback as well.
                        mj.mj_step(m, d, nstep=300)
                        self.assertFalse(d.warning.number.any())
                        np.testing.assert_allclose(d.qpos[:26], m.key(label).qpos[:26], atol=1e-5)

    def check_segment(self, m, d, start, stop):
        initialize_pose(m, d, start)
        limits = m.jnt_range[:26]
        for pose in (m.key(start).qpos, m.key(stop).qpos):
            self.assertTrue((pose[:26] >= limits[:, 0] - 1e-8).all())
            self.assertTrue((pose[:26] <= limits[:, 1] + 1e-8).all())
        for q in np.linspace(m.key(start).qpos, m.key(stop).qpos, 101):
            d.qpos[:] = q
            mj.mj_forward(m, d)
            for c in d.contact:
                self.assertNotIn(3, m.geom_group[c.geom], (start, stop, c.geom))

    def test_demo_lift(self):
        model = mj.MjModel.from_xml_path(scenes()["cell/demo"])
        data = mj.MjData(model)
        initialize_pose(model, data, "cube")
        initial = data.body("orange_cube").xpos[2]
        data.actuator("L_4C2_r_1_joint").ctrl[0] = 0.85536
        mj.mj_step(model, data, nstep=600)
        shoulder = data.actuator("L_joint1").ctrl
        q = shoulder[0]
        for t in np.linspace(0, 1, 900):
            shoulder[0] = q - 0.22 * t
            mj.mj_step(model, data)
        mj.mj_step(model, data, nstep=500)
        self.assertGreater(data.body("orange_cube").xpos[2] - initial, 0.07)
