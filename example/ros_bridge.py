"""Run from an installed package, or set PYTHONPATH to the source tree's src directory."""

from modi_mujoco.coarm7.ros_bridge import main

if __name__ == "__main__":
    raise SystemExit(main())
