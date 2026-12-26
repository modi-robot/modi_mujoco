"""从同级 ROS 仓库生成 CoArm7 物理模型。关节名、安装关系和单位均沿用源描述。"""

import argparse
import hashlib
import json
import shutil
import subprocess
import xml.etree.ElementTree as ET
from copy import deepcopy
from pathlib import Path

import mujoco
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
ROS = ROOT.parent / "modi_coarm7_ros2"
BASE = ROOT / "coarm7"
ASSETS = BASE / "assets"
COMP = BASE / "components"
SUB = ET.SubElement
# 位置伺服的初始参数，单位 Nm/rad 和 Nm·s/rad，尚未做真机辨识。
ARM_KP = (1150, 1030, 680, 540, 295, 260, 210)
ARM_KV = (72, 66, 28, 22, 9, 7, 6)


def values(numbers):
    return " ".join(format(x, ".15g") for x in numbers)


def origin(element):
    # URDF 的 fixed-axis RPY 对应 MJCF 的大写 XYZ 外旋。
    pose = element.find("origin")
    if pose is None:
        return {}
    return {"pos": pose.get("xyz", "0 0 0"), "euler": pose.get("rpy", "0 0 0")}


def add_inertial(body, inertial):
    xyz = origin(inertial)
    tensor = inertial.find("inertia")
    xx, yy, zz, xy, xz, yz = [
        float(tensor.attrib[k]) for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")
    ]
    # fullinertia 必须在连杆坐标系表达。底座惯性系相对底座旋转了 -90 度。
    q = np.empty(4)
    R = np.empty((3, 3))
    mujoco.mju_euler2Quat(q, np.fromstring(xyz["euler"], sep=" "), "XYZ")
    mujoco.mju_quat2Mat(R.ravel(), q)
    I = R @ np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]]) @ R.T
    SUB(
        body,
        "inertial",
        mass=inertial.find("mass").attrib["value"],
        pos=xyz["pos"],
        fullinertia=values([I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]]),
    )


def write_xml(path, tree):
    path.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(tree)
    path.write_text(ET.tostring(tree, encoding="unicode") + "\n", encoding="utf-8")


def build(ros, urdf):
    desc = ros / "coarm7_description"
    # 当前 Xacro 的 link/joint 是字面量，只有 ros2_control 使用宏。
    # 如改成参数化几何，需用 --urdf 指向经 xacro 展开的 URDF。
    source = urdf or desc / "urdf/coarm7.urdf.xacro"
    srdf_path = ros / "coarm7_moveit_config/config/coarm7.srdf"
    initial_path = desc / "config/initial_positions.yaml"
    robot = ET.parse(source).getroot()
    semantic = ET.parse(srdf_path).getroot()
    initial = yaml.safe_load(initial_path.read_text())["initial_positions"]
    links = {e.attrib["name"]: e for e in robot.findall("link")}
    joints = robot.findall("joint")
    if len(links) != 54 or len(joints) != 53:
        raise ValueError("CoArm7 结构有变化。请用 --urdf 提供展开后的模型并检查构建规则。")
    children = {}
    for joint in joints:
        if joint.attrib["type"] not in ("fixed", "revolute"):
            raise ValueError(f"不支持的关节类型 {joint.attrib}")
        children.setdefault(joint.find("parent").attrib["link"], []).append(joint)

    model = ET.Element("mujoco", model="CoArm7")
    model.append(ET.Comment("由 tools/build_mjcf.py 生成，几何参数请在 coarm7_description 修改。"))
    SUB(model, "compiler", angle="radian", eulerseq="XYZ", inertiafromgeom="false", fusestatic="false")
    SUB(
        model,
        "option",
        timestep="0.001",
        integrator="implicitfast",
        gravity="0 0 -9.81",
        impratio="30",
        iterations="80",
        tolerance="1e-10",
        cone="elliptic",
    )
    assets = SUB(model, "asset")

    world = SUB(model, "worldbody")
    exclude = ET.Element("contact")
    pairs = {
        tuple(sorted((e.attrib["link1"], e.attrib["link2"])))
        for e in semantic.findall("disable_collisions")
    }
    # 同一手指的四连杆在销轴处共面。只排除同侧内部几何，不跨指、跨臂屏蔽碰撞。
    for side in "LR":
        for finger in "lr":
            prefix = f"{side}_4C2_{finger}_"
            for i in ("3", "4"):
                for j in ("2", "22"):
                    pairs.add(tuple(sorted((prefix + i, prefix + j))))
    for first, second in sorted(pairs):
        SUB(exclude, "exclude", body1=first, body2=second)

    equality = ET.Element("equality")
    actuators = ET.Element("actuator")
    names = []
    motors = ET.Element("actuator")
    mesh_dir = ASSETS / "meshes"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    mesh_index = {}

    def add_body(parent, name, definition=None):
        link = links[name]
        pose = origin(definition) if definition is not None else {}
        body = SUB(
            parent,
            "body",
            name=name,
            gravcomp="0" if name in ("coarm7_root", "base_link") else "1",
            **pose,
        )
        if definition is not None and definition.attrib["type"] == "revolute":
            joint_name = definition.attrib["name"]
            limit = definition.find("limit").attrib
            is_finger = "_4C2_" in joint_name
            bounds = limit["lower"] + " " + limit["upper"]
            SUB(
                body,
                "joint",
                type="hinge",
                name=joint_name,
                axis=definition.find("axis").attrib["xyz"],
                range=bounds,
                limited="true",
                damping=".09" if is_finger else ".12",
                armature=".00055" if is_finger else ".032",
            )
            q0 = float(initial[joint_name])
            names.append(joint_name)
            mimic = definition.find("mimic")
            if mimic is not None:
                a = float(mimic.get("multiplier", "1"))
                b = float(mimic.get("offset", "0"))
                master = mimic.attrib["joint"]
                if abs(initial[master] * a + b - q0) > 1e-9:
                    raise ValueError(f"{joint_name} 的联动初值与主关节冲突")
                SUB(
                    equality,
                    "joint",
                    joint1=joint_name,
                    joint2=master,
                    polycoef=values([b, a, 0, 0, 0]),
                    solref=".003 1",
                    solimp=".995 .999 .0001",
                )
            else:
                if is_finger:
                    kp, kv = 26, 0.15
                else:
                    index = int(joint_name[-1]) - 1
                    kp, kv = ARM_KP[index], ARM_KV[index]
                effort = limit["effort"]
                if is_finger:
                    group = "left_gripper" if joint_name.startswith("L") else "right_gripper"
                    closed = semantic.find(f"group_state[@name='closed'][@group='{group}']/joint")
                    bounds = f"0 {closed.attrib['value']}"
                else:
                    SUB(
                        motors,
                        "motor",
                        name=joint_name,
                        joint=joint_name,
                        ctrlrange=f"-{effort} {effort}",
                    )
                SUB(
                    actuators,
                    "position",
                    name=joint_name,
                    joint=joint_name,
                    kp=str(kp),
                    kv=str(kv),
                    ctrlrange=bounds,
                    forcerange=f"-{effort} {effort}",
                )

                if is_finger:
                    motors.append(deepcopy(actuators[-1]))
        inertial = link.find("inertial")
        if inertial is not None:
            add_inertial(body, inertial)
        visual = link.find("visual")
        collision = link.find("collision")
        if collision is not None:
            mesh = collision.find("geometry/mesh").attrib
            if (
                len(link.findall("collision")) != 1
                or len(link.findall("visual")) != 1
                or origin(visual) != origin(collision)
                or mesh != visual.find("geometry/mesh").attrib
            ):
                raise ValueError(f"{name} 的碰撞几何已变化，需单独导出")
            filename = Path(mesh["filename"]).name
            source_mesh = desc / "meshes" / filename
            shutil.copyfile(source_mesh, mesh_dir / filename)
            mesh_index[filename] = hashlib.sha256(source_mesh.read_bytes()).hexdigest()
            SUB(assets, "mesh", name=name, file="meshes/" + filename, scale=mesh.get("scale", "1 1 1"))
            geom = SUB(
                body,
                "geom",
                name=name,
                type="mesh",
                mesh=name,
                group="3",
                rgba=".3 .8 .6 .55",
                friction="1 .005 .0001",
                **origin(collision),
            )
            SUB(
                body,
                "geom",
                name=name + "_visual",
                type="mesh",
                mesh=name,
                group="2",
                contype="0",
                conaffinity="0",
                **origin(visual),
            )
            if "_4C2_" in name and name.endswith("_3"):
                # 优先采用指尖接触参数，减小夹持刚性目标时的软接触形变。
                geom.attrib.update(
                    condim="4",
                    friction="1.35 .010 .0001",
                    priority="2",
                    solref=".003 1",
                    solimp=".985 .998 .001",
                )
        elif visual is not None and "_ee_link_" not in name:
            raise ValueError(f"{name} 缺少碰撞形状，请审查导出配置")
        # 八个 ee_link 只保留参考系，不显示 CAD 参考用的形状。
        if name.endswith("_4C2_ee_link_4"):
            side = "left" if name[0] == "L" else "right"
            SUB(body, "site", name=side + "_ee_control_point", size=".004", rgba="0 0 0 0")
        if name.endswith("_4C2_base_link"):
            SUB(
                body,
                "camera",
                name=name[0] + "_wrist",
                pos=".095 0 .02",
                xyaxes="0 1 0 .82 0 .57",
                fovy="75",
            )
        for child in children.get(name, []):
            add_body(body, child.find("child").attrib["link"], child)

    add_body(world, "coarm7_root")
    from finish import paint

    paint(model, ASSETS)
    SUB(world, "site", name="arm_origin", pos="0 0 .81", size=".005", rgba="0 0 0 0")
    ready = dict(initial)
    for j in semantic.find("group_state[@name='ready'][@group='both_arms']").findall("joint"):
        ready[j.get("name")] = float(j.get("value"))

    def fragment(path, part):
        wrapper = ET.Element("mujocoinclude")
        wrapper.append(part)
        write_xml(COMP / path, wrapper)

    fragment("collision.xml", exclude)
    fragment("constraints.xml", equality)
    fragment("actuators/position.xml", actuators)
    fragment("actuators/effort.xml", motors)
    model.remove(world)
    model.tag = "mujocoinclude"
    model.attrib.clear()
    model.find("compiler").set("meshdir", "../assets")
    write_xml(COMP / "bimanual_common.xml", model)
    for prefix, side in zip("LR", ("left", "right")):
        arm = world.find(f".//body[@name='{prefix}_base_link']")
        # Gravity compensation is body-specific. Generate both variants from
        # one tree so the motor scene has no hidden support torque.
        for suffix in ("", "_effort"):
            if suffix:
                for link in arm.iter("body"):
                    link.attrib.pop("gravcomp", None)
            fragment(f"{side}_arm{suffix}.xml", arm)
    for kind, mode in (("pedestal", "position"), ("pedestal", "effort"), ("bimanual", "position")):
        folder = BASE / kind
        suffix = "_effort" if mode == "effort" else ""
        assembly = ET.Element("mujocoinclude")
        SUB(assembly, "include", file="../components/bimanual_common.xml")
        tree = deepcopy(world)
        base = tree.find(".//body[@name='base_link']")
        for child in list(base):
            if child.tag == "body" or kind == "bimanual":
                base.remove(child)
        for side in ("left", "right"):
            SUB(base, "include", file=f"../components/{side}_arm{suffix}.xml")
        assembly.append(tree)
        for part in ("collision", "constraints"):
            SUB(assembly, "include", file=f"../components/{part}.xml")
        write_xml(folder / f"assembly{suffix}.xml", assembly)
        entry = ET.Element("mujoco", model=f"CoArm7 {kind} {mode}")
        SUB(entry, "include", file=f"assembly{suffix}.xml")
        if kind == "pedestal":
            SUB(entry, "include", file="scene_common.xml")
        SUB(entry, "include", file=f"../components/actuators/{mode}.xml")
        keys = SUB(entry, "keyframe")
        for label, pose in (("home", initial), ("ready", ready)):
            targets = [
                pose[a.get("joint")] if a.tag == "position" else 0
                for a in (motors if suffix else actuators)
            ]
            SUB(keys, "key", name=label, qpos=values([pose[n] for n in names]), ctrl=values(targets))
        path = folder / f"{kind}{suffix}.xml"
        write_xml(path, entry)
        result = mujoco.MjModel.from_xml_path(str(path))
        if (result.nq, result.nv, result.nu, result.neq) != (26, 26, 16, 10):
            raise ValueError(path)
        print(path, result.nmesh, "meshes")
    revision = subprocess.run(
        ["git", "-C", str(ros), "rev-parse", "HEAD"], check=False, capture_output=True, text=True
    )
    manifest = {
        "revision": revision.stdout.strip() or None,
        "source": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (source, initial_path, srdf_path)
        },
        "mesh_sha256": mesh_index,
        "units": "m, kg, s, rad",
    }
    (ASSETS / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", dest="ros", type=Path, default=ROS, help="modi_coarm7_ros2 仓库根目录"
    )
    parser.add_argument("--urdf", type=Path, help="可选，已展开的 CoArm7 URDF")
    args = parser.parse_args()
    build(args.ros, args.urdf)
