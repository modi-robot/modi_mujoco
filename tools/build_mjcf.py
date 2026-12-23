#!/usr/bin/env python3
"""从同级 ROS 仓库生成 CoArm7 物理模型。关节名、安装关系和单位均沿用源描述。"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]
ROS = ROOT.parent / "modi_coarm7_ros2"
ASSETS = ROOT / "assets"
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
    xx, yy, zz, xy, xz, yz = [float(tensor.attrib[k]) for k in
                             ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")]
    # fullinertia 必须在连杆坐标系表达。底座惯性系相对底座旋转了 -90 度。
    q = np.empty(4)
    R = np.empty((3, 3))
    mujoco.mju_euler2Quat(q, np.fromstring(xyz["euler"], sep=" "), "XYZ")
    mujoco.mju_quat2Mat(R.ravel(), q)
    I = R @ np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]]) @ R.T
    SUB(body, "inertial", mass=inertial.find("mass").attrib["value"], pos=xyz["pos"],
        fullinertia=values([I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]]))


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
    SUB(model, "option", timestep="0.001", integrator="implicitfast", gravity="0 0 -9.81",
        iterations="80", tolerance="1e-10", cone="elliptic")
    assets = SUB(model, "asset")

    world = SUB(model, "worldbody")
    exclude = ET.Element("contact")
    pairs = {tuple(sorted((e.attrib["link1"], e.attrib["link2"])))
             for e in semantic.findall("disable_collisions")}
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
    positions = []
    controls = []
    mesh_dir = ASSETS / "meshes"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    mesh_index = {}

    def add_body(parent, name, definition=None):
        link = links[name]
        pose = origin(definition) if definition is not None else {}
        body = SUB(parent, "body", name=name, gravcomp="1", **pose)
        if definition is not None and definition.attrib["type"] == "revolute":
            joint_name = definition.attrib["name"]
            limit = definition.find("limit").attrib
            is_finger = "_4C2_" in joint_name
            bounds = limit["lower"] + " " + limit["upper"]
            SUB(body, "joint", type="hinge", name=joint_name,
                axis=definition.find("axis").attrib["xyz"], range=bounds, limited="true",
                damping=".09" if is_finger else ".12", armature=".00055" if is_finger else ".032")
            q0 = float(initial[joint_name])
            positions.append(q0)
            mimic = definition.find("mimic")
            if mimic is not None:
                a = float(mimic.get("multiplier", "1"))
                b = float(mimic.get("offset", "0"))
                master = mimic.attrib["joint"]
                if abs(initial[master] * a + b - q0) > 1e-9:
                    raise ValueError(f"{joint_name} 的联动初值与主关节冲突")
                SUB(equality, "joint", joint1=joint_name, joint2=master,
                    polycoef=values([b, a, 0, 0, 0]), solref=".003 1", solimp=".995 .999 .0001")
            else:
                controls.append(q0)
                if is_finger:
                    kp, kv = 26, .15
                else:
                    index = int(joint_name[-1]) - 1
                    kp, kv = ARM_KP[index], ARM_KV[index]
                effort = limit["effort"]
                SUB(actuators, "position", name=joint_name, joint=joint_name,
                    kp=str(kp), kv=str(kv), ctrlrange=bounds, forcerange=f"-{effort} {effort}")

        inertial = link.find("inertial")
        if inertial is not None:
            add_inertial(body, inertial)
        visual = link.find("visual")
        collision = link.find("collision")
        if collision is not None:
            # 这一版每个实体的 visual 与 collision 相同，保留一份 mesh 同时渲染和接触。
            mesh = collision.find("geometry/mesh").attrib
            if (len(link.findall("collision")) != 1 or len(link.findall("visual")) != 1
                    or origin(visual) != origin(collision)
                    or mesh != visual.find("geometry/mesh").attrib):
                raise ValueError(f"{name} 的碰撞几何已变化，需单独导出")
            filename = Path(mesh["filename"]).name
            source_mesh = desc / "meshes" / filename
            shutil.copyfile(source_mesh, mesh_dir / filename)
            mesh_index[filename] = hashlib.sha256(source_mesh.read_bytes()).hexdigest()
            SUB(assets, "mesh", name=name, file="meshes/" + filename,
                scale=mesh.get("scale", "1 1 1"))
            geom = SUB(body, "geom", name=name, type="mesh", mesh=name,
                       friction="1 .005 .0001", **origin(collision))
            if "_4C2_" in name and name.endswith("_3"):
                # 优先采用指尖接触参数，减小夹持刚性目标时的软接触形变。
                geom.attrib.update(priority="1", solref=".005 1", solimp=".985 .998 .001")
        elif visual is not None and "_ee_link_" not in name:
            raise ValueError(f"{name} 缺少碰撞形状，请审查导出配置")
        # 八个 ee_link 只保留参考系，不显示 CAD 参考用的形状。
        if name.endswith("_4C2_ee_link_4"):
            SUB(body, "site", name=name[0] + "_tcp", size=".004", rgba="0 0 0 0")
        for child in children.get(name, []):
            add_body(body, child.find("child").attrib["link"], child)

    add_body(world, "coarm7_root")
    for part, filename in ((exclude, "collision"), (equality, "gripper"), (actuators, "position")):
        relative = f"components/{filename}.xml"
        wrapper = ET.Element("mujocoinclude")
        wrapper.append(part)
        write_xml(ASSETS / relative, wrapper)
        # 3.3.7 对嵌套 include 相对路径的解析依赖入口路径。两个入口均在仓库下一层。
        SUB(model, "include", file="../assets/" + relative)

    SUB(SUB(model, "keyframe"), "key", name="home", qpos=values(positions), ctrl=values(controls))
    from finish import paint
    paint(model, ASSETS)
    write_xml(ASSETS / "robot.xml", model)
    manifest = {"source": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in (source, initial_path, srdf_path)},
                "mesh_sha256": mesh_index, "units": "m, kg, s, rad"}
    (mesh_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    result = mujoco.MjModel.from_xml_path(str(ROOT / "scenes/pedestal.xml"))
    if (result.nq, result.nu, result.neq) != (26, 16, 10):
        raise ValueError("关节数量、执行器数量或联动约束数量变化")
    print(f"CoArm7: {result.nq} joints, {result.nu} actuators, {result.neq} mimic, "
          f"{result.nmesh} meshes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ros", type=Path, default=ROS, help="modi_coarm7_ros2 仓库根目录")
    parser.add_argument("--urdf", type=Path, help="可选，已展开的 CoArm7 URDF")
    args = parser.parse_args()
    build(args.ros, args.urdf)
