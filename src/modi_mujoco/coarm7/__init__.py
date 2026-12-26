"""Absolute paths work from a checkout and from an installed wheel."""

import json
from pathlib import Path

from .joint_resolver import JointResolver

# A source checkout stores the MJCF at repository level for native viewers.
if (Path(__file__).parent / "data").is_dir():
    ROOT = Path(__file__).parent / "data"
else:
    ROOT = Path(__file__).resolve().parents[3] / "coarm7"


def pedestal_xml(*, effort=False) -> str:
    name = "pedestal_effort.xml" if effort else "pedestal.xml"
    return str(ROOT / "pedestal" / name)


def bimanual_xml() -> str:
    return str(ROOT / "bimanual/bimanual.xml")


def cell_xml() -> str:
    return str(ROOT / "cell/cell.xml")


def scenes() -> dict[str, str]:
    """Map short CLI names to all installed XML entry points."""
    catalog = json.loads((ROOT / "scenes.json").read_text())
    result = {}
    for item in catalog["scenes"]:
        path = Path(item)
        name = path.stem
        if path.parent.name == "task_scenes":
            name = path.parts[0] + "/" + name.removesuffix("_scene").removesuffix("_cell")
        elif name == "pedestal_effort":
            name = "effort"
        result[name] = str(ROOT / path)
    return result


__all__ = ["JointResolver", "bimanual_xml", "cell_xml", "pedestal_xml", "scenes"]
