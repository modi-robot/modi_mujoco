"""Static poses for resetting independent CoArm7 handover training episodes."""
import json
from pathlib import Path

import mujoco as mj
import numpy as np


def make_bridge_bank(model, count=65):
    """Return arm q, board xyz and both wrist poses as float32 NumPy arrays.

    Shapes are (N, 2, 7), (N, 3) and (N, 14). Sample one row at reset only.
    The right pad centre starts 0 to 263 mm away from its grasp point.
    The board has identity orientation. As in LineTask, initialize the left
    gripper at .654 with servo target .666. For a two-hand start use row 0.
    """
    if count < 2:
        raise ValueError("At least two handover distances are needed")
    source = Path(__file__).resolve().parent / "data/starts.json"
    seeds = json.loads(source.read_text())
    near, far = seeds["transfer"], seeds["pick_up"]
    q0, q1 = np.asarray(near["q"]), np.asarray(far["q"])
    p0, p1 = np.asarray(near["center"]), np.asarray(far["center"])
    arms = np.empty((count, 2, 7), dtype=np.float32)
    positions = np.empty((count, 3), dtype=np.float32)
    sensors = np.empty((count, 2, 7), dtype=np.float32)
    jac = np.empty((6, model.nv))
    damping = 1e-5 * np.eye(6)
    d = mj.MjData(model)
    d.qpos[7:13], d.qpos[20:26] = .654, .5
    for i, t in enumerate(np.linspace(0., 1., count)):
        # A fixed x=.35 at intermediate y would push J6 past its limit.
        # Move both wrists inward to keep the board vertical and reachable.
        pos = p0 + t * (p1 - p0)
        pos[0] -= .08 * np.sin(np.pi * t)
        positions[i] = d.qpos[27:30] = pos
        # Each grasp point is 10 mm above the board centre. The wrist origin
        # is 130 mm above its pad centre. The right hand may start raised.
        goals = (pos + [0., .065, .140], [pos[0], p0[1] - .065, pos[2] + .140 + .040*t])
        for j, side in enumerate("LR"):
            cols = slice(13*j, 13*j + 7)
            lo, hi = model.jnt_range[cols].T
            q = d.qpos[cols]
            q[:] = (1. - t) * q0[j] + t * q1[j]
            body = d.body(side + "_4C2_base_link")
            sign = (-1., 1.)[j]
            orient = np.array([[0., sign, 0.], [sign, 0., 0.], [0., 0., -1.]])
            for _ in range(30):
                mj.mj_kinematics(model, d)
                mj.mj_comPos(model, d)
                rotation = orient @ body.xmat.reshape(3, 3).T
                angular = .5 * (rotation - rotation.T)[[2, 0, 1], [1, 2, 0]]
                error = np.r_[goals[j] - body.xpos, angular]
                if np.linalg.norm(error) < 1e-7:
                    break
                mj.mj_jacBody(model, d, jac[:3], jac[3:], body.id)
                J = jac[:, cols]
                dq = J.T @ np.linalg.solve(J @ J.T + damping, error)
                q[:] = np.clip(q + dq, lo + .001, hi - .001)
            else:
                raise ValueError(f"Unreachable handover reset {i}, side {side}")
            arms[i, j] = q
            sensors[i, j, :3], sensors[i, j, 3:] = body.xpos, body.xquat
        mj.mj_forward(model, d)
        if d.ncon and np.min(d.contact.dist) < -1e-5:
            raise ValueError(f"Penetration at handover reset {i}")
    return arms, positions, sensors.reshape(count, 14)
