"""无图形窗口的模型回归。运行 python3 tests/test_kinematics.py -v。"""

import unittest
import xml.etree.ElementTree as ET
from importlib.util import find_spec
from pathlib import Path

import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCENE = ROOT / "coarm7/pedestal/pedestal.xml"
ROS = ROOT.parent / "modi_coarm7_ros2"


def rotation(axis, angle):
    """使用罗德里格公式独立计算转轴旋转，不调用 MuJoCo 正运动学。"""
    x, y, z = axis / np.linalg.norm(axis)
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * skew + (1 - np.cos(angle)) * (skew @ skew)


def urdf_frames(robot, q):
    """根据 URDF 的父子关系计算所有连杆在 coarm7_root 下的齐次变换。"""
    frames = {"coarm7_root": np.eye(4)}
    remaining = list(robot.findall("joint"))
    while remaining:
        previous = len(remaining)
        for joint in remaining.copy():
            parent = joint.find("parent").attrib["link"]
            if parent not in frames:
                continue
            child = joint.find("child").attrib["link"]
            local = np.eye(4)
            origin = joint.find("origin")
            if origin is not None:
                local[:3, 3] = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
                rpy = np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
                for axis, angle in zip(np.eye(3), rpy):
                    local[:3, :3] = rotation(axis, angle) @ local[:3, :3]
            if joint.attrib["type"] == "revolute":
                axis = np.fromstring(joint.find("axis").attrib["xyz"], sep=" ")
                local[:3, :3] = local[:3, :3] @ rotation(axis, q[joint.attrib["name"]])
            frames[child] = frames[parent] @ local
            remaining.remove(joint)
        if previous == len(remaining):
            raise ValueError("源模型的关节树存在无法解析的连接")
    return frames


@unittest.skipUnless(
    (ROS / "coarm7_description/urdf/coarm7.urdf.xacro").is_file() and find_spec("yaml"),
    "Requires sibling modi_coarm7_ros2 description and MoveIt configuration",
)
class TestCoArm7(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import yaml

        cls.m = mj.MjModel.from_xml_path(str(SCENE))
        cls.robot = ET.parse(ROS / "coarm7_description/urdf/coarm7.urdf.xacro")
        cls.home = yaml.safe_load(
            (ROS / "coarm7_description/config/initial_positions.yaml").read_text()
        )["initial_positions"]
        cls.semantic = ET.parse(ROS / "coarm7_moveit_config/config/coarm7.srdf")

    def setUp(self):
        self.d = mj.MjData(self.m)
        mj.mj_resetDataKeyframe(self.m, self.d, self.m.key("home").id)
        mj.mj_forward(self.m, self.d)

    def test_description_and_initial_state(self):
        m, d = self.m, self.d
        self.assertEqual((m.nq, m.nv, m.nu, m.neq, m.nmesh), (26, 26, 16, 10, 45))
        self.assertEqual(set(self.home), {m.joint(i).name for i in range(m.njnt)})
        for joint in self.robot.findall("joint[@type='revolute']"):
            name = joint.attrib["name"]
            limit = joint.find("limit").attrib
            bounds = [float(limit["lower"]), float(limit["upper"])]
            np.testing.assert_allclose(m.joint(name).range, bounds)
            self.assertAlmostEqual(d.joint(name).qpos[0], self.home[name])
            if joint.find("mimic") is None:
                self.assertEqual(m.actuator(name).trnid[0], m.joint(name).id)
                np.testing.assert_allclose(
                    m.actuator(name).ctrlrange, [0, 0.85536] if "_4C2_" in name else bounds
                )
                self.assertAlmostEqual(d.actuator(name).ctrl[0], self.home[name])
        self.assertEqual(d.ncon, 0)
        start = d.qpos.copy()
        mj.mj_step(m, d, nstep=1000)
        self.assertEqual(d.ncon, 0)
        np.testing.assert_allclose(d.qpos, start, atol=1e-9)

    def test_fk_against_all_urdf_links(self):
        m, d = self.m, self.d
        ready = self.semantic.find("group_state[@name='ready'][@group='both_arms']")
        poses = [
            self.home,
            {
                **self.home,
                **{j.attrib["name"]: float(j.attrib["value"]) for j in ready.findall("joint")},
            },
        ]
        rng = np.random.default_rng(42)
        for _ in range(6):
            target = {name: rng.uniform(*m.joint(name).range) for name in self.home}
            for joint in self.robot.findall("joint"):
                mimic = joint.find("mimic")
                if mimic is not None:
                    target[joint.attrib["name"]] = target[mimic.attrib["joint"]] * float(
                        mimic.attrib["multiplier"]
                    ) + float(mimic.attrib["offset"])
            poses.append(target)
        for index, pose in enumerate(poses):
            for name, position in pose.items():
                d.joint(name).qpos[0] = position
            mj.mj_forward(m, d)
            if index < 2:
                self.assertEqual(d.ncon, 0)
            for name, matrix in urdf_frames(self.robot, pose).items():
                body = d.body(name)
                np.testing.assert_allclose(body.xpos, matrix[:3, 3], atol=1e-9, rtol=0, err_msg=name)
                np.testing.assert_allclose(
                    body.xmat.reshape(3, 3), matrix[:3, :3], atol=1e-9, rtol=0, err_msg=name
                )

    def test_dual_trajectory_and_grippers(self):
        m, d = self.m, self.d
        ready = self.semantic.find("group_state[@name='ready'][@group='both_arms']")
        target = {j.attrib["name"]: float(j.attrib["value"]) for j in ready.findall("joint")}
        for side, group in (("L", "left_gripper"), ("R", "right_gripper")):
            closed = self.semantic.find(f"group_state[@name='closed'][@group='{group}']/joint")
            target[side + "_4C2_r_1_joint"] = float(closed.attrib["value"])
        for pose in (target, self.home):
            initial = d.ctrl.copy()
            final = np.array([pose[m.actuator(i).name] for i in range(m.nu)])
            for step in range(1200):
                # 模拟 100 Hz 手臂轨迹控制器和同时下发的夹爪终点命令。
                if step % 10 == 0:
                    s = min(1, step / 800)
                    d.ctrl[:] = initial + (final - initial) * (3 - 2 * s) * s * s
                    for side in "LR":
                        name = side + "_4C2_r_1_joint"
                        d.actuator(name).ctrl[0] = pose[name]
                mj.mj_step(m, d)
                self.assertEqual(d.ncon, 0)
                slave = d.qpos[m.jnt_qposadr[m.eq_obj1id]]
                master = d.qpos[m.jnt_qposadr[m.eq_obj2id]]
                self.assertLess(np.max(np.abs(slave - master)), 0.001)
                self.assertLess(np.max(np.abs(d.qvel)), 2.0)
            np.testing.assert_allclose(
                d.qpos[m.jnt_qposadr[m.actuator_trnid[:, 0]]], final, atol=0.001, rtol=0
            )
            self.assertLess(np.max(np.abs(d.qvel)), 0.01)

    def test_contacts_stop_only_the_blocked_gripper(self):
        # 在左手两指之间加一个直径 24 mm 的固定量规。夹爪必须停住，右臂仍应正常闭合。
        spec = mj.MjSpec.from_file(str(SCENE))
        support = spec.worldbody.add_body(name="test_support", mocap=True)
        support.add_geom(name="gauge", type=mj.mjtGeom.mjGEOM_SPHERE, size=[0.012, 0, 0])
        m = spec.compile()
        d = mj.MjData(m)
        mj.mj_resetDataKeyframe(m, d, m.key("home").id)
        mj.mj_forward(m, d)
        tcp = d.site("left_ee_control_point")
        d.mocap_pos[0] = tcp.xpos - 0.010 * tcp.xmat.reshape(3, 3)[:, 2]
        for side in "LR":
            d.actuator(side + "_4C2_r_1_joint").ctrl[0] = 0.85536
        for _ in range(1000):
            mj.mj_step(m, d)
            if d.ncon:
                self.assertGreater(min(d.contact.dist), -0.0005)
        self.assertEqual(d.ncon, 2)
        self.assertEqual(
            {m.geom(i).name for pair in d.contact.geom for i in pair},
            {"gauge", "L_4C2_l_3", "L_4C2_r_3"},
        )
        self.assertTrue(0.54 < d.joint("L_4C2_r_1_joint").qpos[0] < 0.58)
        self.assertAlmostEqual(d.joint("R_4C2_r_1_joint").qpos[0], 0.85536, places=4)


if __name__ == "__main__":
    unittest.main()
