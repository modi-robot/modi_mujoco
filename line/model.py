"""Physical CoArm7 conveyor, free memory module and open fixture. SI units."""
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj


ASSETS = Path(__file__).resolve().parents[1] / "assets"


def xml() -> str:
    """Append one belt DOF and one free rigid body after the 26 robot joints.

    The belt is a sliding massive box. To drive it, set its X velocity before
    each step. Both hands interact with the module solely by friction.
    """
    root = ET.parse(ASSETS / "robot.xml").getroot()
    root.find("compiler").set("meshdir", str(ASSETS))
    for include in root.findall("include"):
        include.set("file", str((ASSETS / include.get("file")).resolve()))
    for key in root.findall("keyframe/key"):
        key.set("qpos", key.get("qpos") + " 0 .35 .26 .62 1 0 0 0")
    option = root.find("option")
    option.set("impratio", "30")
    # Older MuJoCo releases opt in to multiple contact points for convex
    # faces. One point alone lets an end-grasped flat module pitch and slip.
    if hasattr(mj.mjtEnableBit, "mjENBL_MULTICCD"):
        flag = option.find("flag")
        if flag is None:
            flag = ET.SubElement(option, "flag")
        flag.set("multiccd", "enable")
    # Finite pads resist twisting as well as translation. Keep the original
    # STL meshes as collision surfaces, including the moving finger linkages.
    for side in "LR":
        for jaw in "lr":
            pad = root.find(f".//geom[@name='{side}_4C2_{jaw}_3']")
            pad.attrib.update(condim="4", friction="1.35 .010 .0001", priority="2",
                              solref=".003 1", solimp=".985 .998 .001")
    world = root.find("worldbody")
    belt = ET.SubElement(world, "body", name="conveyor", pos=".35 .26 .58")
    ET.SubElement(belt, "joint", name="belt_slide", type="slide", axis="1 0 0",
                  limited="false")
    ET.SubElement(belt, "inertial", pos="0 0 0", mass="100",
                  diaginertia=".406667 1.473333 1.873333")
    contact = dict(solref=".004 1", solimp=".98 .995 .001", friction=".9 .003 .0001")
    ET.SubElement(belt, "geom", name="belt", type="box", size=".21 .11 .01",
                  rgba=".16 .19 .22 1", **contact)
    mount = ET.SubElement(world, "body", name="fixture", mocap="true", pos=".35 -.26 .59")
    # Five solids leave a 24 x 178 mm unobstructed opening, 14 mm deep.
    parts = [("floor", "0 0 -.003", ".018 .095 .003")]
    for suffix, sign in (("neg", -1), ("pos", 1)):
        parts.append(("x_" + suffix, f"{sign*.015} 0 .007", ".003 .089 .007"))
        parts.append(("y_" + suffix, f"0 {sign*.092} .007", ".018 .003 .007"))
    for label, pos, size in parts:
        ET.SubElement(mount, "geom", type="box", name="slot_" + label, pos=pos,
                      size=size, rgba=".12 .15 .18 1", **contact)
    module = ET.SubElement(world, "body", name="module", pos=".35 .26 .62")
    ET.SubElement(module, "freejoint", name="module_free")
    # Uniform 45 g rectangular solid with dimensions .016 x .170 x .060.
    ET.SubElement(module, "inertial", pos="0 0 0", mass=".045",
                  diaginertia=".000121875 .000014460 .000109335")
    ET.SubElement(module, "geom", name="board", type="box", size=".008 .085 .030",
                  rgba=".02 .48 .27 1", **contact)
    return ET.tostring(root, encoding="unicode")


def build() -> mj.MjModel:
    model = mj.MjModel.from_xml_string(xml())
    if model.nq != 34 or model.nv != 33 or model.nu != 16:
        raise ValueError("Unexpected CoArm7 joint layout")
    return model
