"""Native MuJoCo viewer and headless scene checks."""

import argparse
import time
from pathlib import Path

import mujoco
import numpy as np

from . import scenes


def initialize_pose(model, data, keyframe=None):
    name = "home" if keyframe is None else keyframe
    key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, name)
    if key >= 0:
        mujoco.mj_resetDataKeyframe(model, data, key)
    elif keyframe is not None:
        raise ValueError(f"Unknown keyframe: {name}")
    else:
        mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)


def add_scene_arguments(parser):
    scene = parser.add_mutually_exclusive_group()
    scene.add_argument("xml", nargs="?", help="Custom MJCF path")
    scene.add_argument("--scene", choices=scenes(), default="pedestal")
    parser.add_argument("--keyframe", help="Initial pose, e.g. home or ready")
    parser.add_argument(
        "--walls", action="store_true", help="Enable collision on the three transparent Cell panels"
    )
    parser.add_argument("--no-sheet", action="store_true", help="Hide the Cell work mat")


def scene_path(args):
    return Path(args.xml or scenes()[args.scene]).expanduser().resolve()


def configure_cell(model, walls=False, no_sheet=False):
    """The structural rails and worktop always collide."""
    if walls:
        for name in ("cell_left", "cell_right", "cell_back"):
            idx = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
            if idx >= 0:
                model.geom_contype[idx] = model.geom_conaffinity[idx] = 1
    if no_sheet:
        idx = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "sheet")
        if idx >= 0:
            model.geom_rgba[idx, 3] = 0


def main():
    parser = argparse.ArgumentParser(prog="python -m modi_mujoco.coarm7.launch", description=__doc__)
    add_scene_arguments(parser)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--static", action="store_true", help="Display without advancing physics")
    mode.add_argument(
        "--headless", type=int, metavar="STEPS", help="Run a fixed number of steps without a window"
    )
    args = parser.parse_args()
    path = scene_path(args)
    if not path.is_file():
        parser.error(f"File not found: {path}")
    try:
        model = mujoco.MjModel.from_xml_path(str(path))
        configure_cell(model, args.walls, args.no_sheet)
        data = mujoco.MjData(model)
        initialize_pose(model, data, args.keyframe)
    except ValueError as error:
        parser.error(str(error))
    if args.headless is not None:
        if args.headless < 1:
            parser.error("STEPS must be positive")
        mujoco.mj_step(model, data, nstep=args.headless)
        if data.warning.number.any() or not np.isfinite(data.qpos).all():
            raise RuntimeError("Physics warnings or invalid positions")
        print(f"{path.name}  nq={model.nq}  nu={model.nu}  t={data.time:.3f}s  contacts={data.ncon}")
        return
    from mujoco import viewer

    if not args.static:
        viewer.launch(model, data)
        return
    with viewer.launch_passive(model, data) as window:
        with window.lock():
            mujoco.mjv_defaultFreeCamera(model, window.cam)
        while window.is_running():
            with window.lock():
                mujoco.mj_forward(model, data)
            window.sync()
            time.sleep(1 / 60)


if __name__ == "__main__":
    main()
