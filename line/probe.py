"""Open-loop mechanical benchmark. This does not train or load an RL policy.

Run "python probe.py" for the independent motion reference. Only initial state,
belt velocity and the original 16 actuator commands are set by this probe.
"""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline

if __package__:
    from .model import build
else:
    from model import build


DEMO = Path(__file__).resolve().parent / "data/demo.json"
OPEN = .45
CLOSED = .675
LEFT = {"L_4C2_l_3", "L_4C2_r_3"}
RIGHT = {"R_4C2_l_3", "R_4C2_r_3"}
PHASES = [
    # name, seconds, left drive angle, right drive angle
    ("feed", .8, OPEN, OPEN),
    ("approach", 1., OPEN, OPEN),
    ("gripL", .4, CLOSED, OPEN),
    ("lift", 1., CLOSED, OPEN),
    ("carry", 3.25, CLOSED, OPEN),
    ("receive", 1., CLOSED, OPEN),
    ("gripR", .4, CLOSED, CLOSED),
    ("openL", .4, OPEN, CLOSED),
    ("retract", 1., OPEN, CLOSED),
    ("deliver", 3.25, OPEN, CLOSED),
    ("insert", 1., OPEN, CLOSED),
    ("openR", .4, OPEN, OPEN),
    ("away", 1., OPEN, OPEN),
    ("settle", .4, OPEN, OPEN),
]


def contacts(m, d):
    result = set()
    board = m.geom("board").id
    for contact in d.contact:
        if board in contact.geom:
            other = contact.geom2 if contact.geom1 == board else contact.geom1
            result.add(m.geom(other).name)
    return result


def run(m, demo_path=DEMO, on_frame=None):
    """Play the geometric reference once. An optional callback can record RGB."""
    demo = json.loads(Path(demo_path).read_text())
    demo["away"] = demo["insert"][::-1]
    first = np.asarray(demo["approach"][0])
    d = mj.MjData(m)
    d.qpos[:7] = d.ctrl[:7] = first[:7]
    d.qpos[13:20] = d.ctrl[8:15] = first[7:]
    d.qpos[7:13] = d.qpos[20:26] = d.ctrl[7] = d.ctrl[15] = OPEN
    d.joint("module_free").qpos[0] = .34  # 10 mm before station A
    mj.mj_forward(m, d)
    if d.ncon and any(m.geom("board").id not in c.geom for c in d.contact):
        raise ValueError("Unexpected initial collision")
    dt = m.opt.timestep
    positions = {}
    touched = {}
    report = []
    worst_depth = 0.
    for phase, seconds, left, right in PHASES:
        n = round(seconds / dt)
        time = np.arange(1, n + 1) / n
        smooth = time**2 * (3 - 2*time)
        fingers = ((1. - smooth[:, None])*d.ctrl[[7, 15]]
                   + smooth[:, None]*np.array([left, right]))
        target = None
        if phase in demo:
            points = np.asarray(demo[phase])
            target = CubicSpline(np.linspace(0., 1., len(points)), points)(smooth)
        # Let the drives settle after each move. No command resets the board.
        for i in range(n + round(.2/dt)):
            j = min(i, n-1)
            if target is not None:
                d.ctrl[:7], d.ctrl[8:15] = target[j, :7], target[j, 7:]
            d.ctrl[[7, 15]] = fingers[j]
            d.qvel[26] = .0125*(1. - np.cos(2*np.pi*time[j])) if phase == "feed" else 0.
            mj.mj_step(m, d)
            if d.ncon:
                worst_depth = max(worst_depth, -float(np.min(d.contact.dist)))
            if on_frame is not None:
                on_frame(m, d, phase)
        state = d.joint("module_free").qpos
        positions[phase] = state[:3].copy()
        touched[phase] = contacts(m, d)
        angle = 2*np.arccos(np.clip(abs(state[3]), 0., 1.))
        report.append(dict(phase=phase, t=round(d.time, 4),
                           center_mm=np.round(state[:3]*1000, 4).tolist(),
                           rotation_deg=round(float(np.degrees(angle)), 4),
                           contact=sorted(touched[phase])))
    goal = d.mocap_pos[0] + [0., 0., .03]
    error = positions["settle"] - goal
    checks = {
        "fed_on_belt": "belt" in touched["feed"] and abs(positions["feed"][0]-.35) < .001,
        "left_lift": LEFT <= touched["lift"] and positions["lift"][2] > .66,
        "two_hand_overlap": LEFT | RIGHT <= touched["gripR"] and positions["gripR"][2] > .64,
        "right_only": touched["retract"] == RIGHT and positions["retract"][2] > .64,
        "delivered": RIGHT <= touched["deliver"] and positions["deliver"][1] < -.25,
        "released_and_seated": touched["settle"] == {"slot_floor"}
                               and np.max(abs(error[:2])) < .004 and abs(error[2]) < .0005
                               and angle < np.deg2rad(2.)
                               and np.linalg.norm(d.qvel[27:]) < .01,
    }
    return dict(reference="fixed IK, no policy", mujoco=mj.__version__,
                checks={k: bool(v) for k, v in checks.items()},
                passed=all(checks.values()), phases=report,
                max_contact_depth_mm=round(worst_depth * 1000, 4),
                final_offset_mm=np.round(error * 1000, 4).tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", type=Path, default=DEMO)
    args = parser.parse_args()
    result = run(build(), args.demo)
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        raise SystemExit(1)
