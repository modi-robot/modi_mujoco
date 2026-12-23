"""Standalone CoArm7 physics. ROS 2 and training packages are optional."""
from pathlib import Path

from .sim import CoArm7

__all__ = ["CoArm7", "scene_path"]


def scene_path() -> Path:
    """Absolute path to the bundled dual-arm scene, including its mesh tree."""
    return Path(__file__).resolve().parent / "scenes" / "pedestal.xml"
