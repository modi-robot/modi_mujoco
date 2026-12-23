"""Launch the native MuJoCo viewer or simulate a fixed number of steps."""
import argparse
import json

import numpy as np

from . import CoArm7, scene_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true",
                        help="Run without a display server or GL context")
    parser.add_argument("--steps", type=int, metavar="N",
                        help="Number of physics steps in headless mode (default 100)")
    args = parser.parse_args(argv)
    if args.steps is not None and (not args.headless or args.steps < 1):
        parser.error("--steps requires --headless and a positive integer")

    sim = CoArm7(scene_path())
    if not args.headless:
        from mujoco import viewer
        viewer.launch(sim.model, sim.data)
        return

    steps = args.steps or 100
    sim.step(steps)
    model, data = sim.model, sim.data
    if not (np.isfinite(sim.feedback()).all()
            and np.isclose(data.time, steps * model.opt.timestep)):
        raise RuntimeError("Simulation did not advance cleanly")
    print(json.dumps(dict(steps=steps, seconds=round(data.time, 9),
                          joints=model.njnt, actuators=model.nu,
                          mimic=model.neq, contacts=data.ncon)))


if __name__ == "__main__":
    main()
