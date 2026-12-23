"""Re-integrate a complete conveyor run, including the post-release motion.

Only replay the initial state, belt speed, fixture and 16 motor commands.
Recorded states are used solely to measure reconstruction error. Sensor forces
match LineTask's max-contact reduction. A separate normal-force measurement
sums *all* normal loads on each jaw, which can exceed the displayed peak.
"""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from env import PADS, instrument


def first(mask):
    hits = np.flatnonzero(mask)
    return int(hits[0]) if len(hits) else None


def motion(q, period):
    if len(q) < 3:
        return None
    velocity = np.diff(q, axis=0) / period
    acceleration = np.diff(velocity, axis=0) / period
    flips = [np.count_nonzero(np.diff(np.sign(v[np.abs(v) > .08]))) for v in velocity.T]
    return dict(duration_s=round(len(velocity)*period, 4),
                rms_acc_rad_s2=round(float(np.mean(acceleration**2)**.5), 4),
                peak_speed_rad_s=round(float(np.abs(velocity).max()), 4),
                reversals_above_008_rad_s=int(sum(flips)))


def replay(src):
    m = instrument()
    d = mj.MjData(m)
    dt = m.opt.timestep
    steps = round(.018 / dt)
    spec = mj.mjtState.mjSTATE_FULLPHYSICS
    state = src['initial'].copy()
    controls, reference = src['control'], src['states']
    speed, slot = float(src['speed']), src['slot'].astype(float)
    stages = src['stages'].reshape(-1)
    count = len(controls)
    if not count or reference.shape != (count, len(state)) or len(stages) != count:
        raise ValueError("Inconsistent assembly recording lengths")
    if not all(np.isfinite(v).all() for v in (state, controls, reference, stages, speed, slot)):
        raise ValueError("Non-finite assembly recording")
    # Stable stages are counted after each 18-ms interval. Recompute stage
    # changes from sensors and free-body geometry independently of the labels.
    total = count * steps
    targets = np.array([[0, .085, 0], [0, -.085, 0]])
    bottom = targets - [0, 0, .030]
    grip = np.array([[0, .065, .010], [0, -.065, .010]])
    forces = np.zeros((total, 14))
    normal = np.zeros((total, 4))
    contact = np.zeros((total, 5), dtype=bool)  # L, R, belt, socket, socket floor
    board = np.empty((total, 7))
    arms = np.empty((count+1, 14))
    axes = np.r_[1:8, 14:21]
    arms[0] = state[axes]
    fingers = {name: i//2 for i, name in enumerate(PADS)}
    names = [m.geom(i).name for i in range(m.ngeom)]
    unexpected = set()
    wrench, rot = np.empty(6), np.empty(9)
    error = penetration = 0.
    cross_hits = stage = stable = 0
    reached = {}
    observed = np.zeros(count, dtype=int)
    for i, ctrl in enumerate(controls):
        # Match rollout's per-command solver warm-start reset. Never set pose
        # or velocity from the next recorded state.
        mj.mj_resetData(m, d)
        mj.mj_setState(m, d, state, spec)
        d.qvel[26] = speed
        d.mocap_pos[0] = slot
        d.ctrl[:] = ctrl
        for k in range(i*steps, (i+1)*steps):
            mj.mj_step(m, d)
            for ci, c in enumerate(d.contact):
                a, b = (names[g] for g in c.geom)
                penetration = max(penetration, -float(c.dist))
                if 'board' not in (a, b):
                    unexpected.add(tuple(sorted((a, b))))
                    cross_hits += int({a[:2], b[:2]} == {'L_', 'R_'})
                    continue
                other = b if a == 'board' else a
                if other in fingers:
                    mj.mj_contactForce(m, d, ci, wrench)
                    normal[k, fingers[other]] += max(0., wrench[0])
                contact[k] |= (other.startswith('L_'), other.startswith('R_'),
                               other == 'belt', other.startswith('slot_'), other == 'slot_floor')
            forces[k] = np.linalg.norm(d.sensordata[14:].reshape(14, 3), axis=1)
            mj.mju_quat2Mat(rot, d.qpos[30:34])
            r = rot.reshape(3, 3)
            delta = d.qpos[27:30] + bottom @ r.T - slot - targets
            xy = np.linalg.norm(delta[:, :2], axis=1).max()
            lo, hi = delta[:, 2].min(), delta[:, 2].max()
            speed_xyz = np.linalg.norm(d.qvel[27:30])
            speed_rot = np.linalg.norm(d.qvel[30:33])
            socket = forces[k, 8:13].sum()
            seated = xy < .0048 and max(abs(lo), abs(hi)) < .0015 and socket > .08 and hi-lo < .002
            board[k] = (xy, lo, hi, speed_xyz, speed_rot, seated, r[2, 2])
        mj.mj_getState(m, d, state, spec)
        error = max(error, float(np.abs(state-reference[i]).max()))
        arms[i+1] = state[axes]
        if stage < 7:
            hand = d.sensordata[:14].reshape(2, 7)
            gaps = []
            for wrist, target in zip(hand, d.qpos[27:30] + grip @ r.T):
                pad = np.empty(3)
                mj.mju_rotVecQuat(pad, np.array([0., 0., .130]), wrist[3:])
                gaps.append(np.linalg.norm(wrist[:3] + pad - target))
            jaw = forces[k, :8].reshape(2, 2, 2).max(axis=2)
            left, right = (jaw.min(axis=1) > .04) & (np.array(gaps) < .023)
            opened = (d.qpos[[7, 20]] < .535) & (jaw.max(axis=1) < .02)
            free = forces[k, 13] < .03 and socket < .03 and lo > .021
            lined = xy < .0038 and lo >= .013 and hi < .100 and hi-lo < .004
            released = opened.all() and speed_xyz < .012 and speed_rot < .20
            passed = [left, left and free, left and right and free,
                      right and opened[0] and free, right and opened[0] and (lined or seated),
                      right and seated, seated and released][stage]
            stable = stable + 1 if passed else 0
            if stable >= (3, 3, 3, 6, 3, 3, 12)[stage]:
                stage += 1
                stable = 0
                reached[stage] = i+1
        observed[i] = stage

    def boundary(level):
        return reached.get(level, count)*steps

    def timestamp(idx):
        return round((idx+1)*dt, 6) if idx is not None else None

    def recontacts(start, side):
        gap = first(~contact[start:, side])
        if gap is None:
            return dict(clear_s=None, recontact_steps=None)
        idx = start+gap
        return dict(clear_s=timestamp(idx), recontact_steps=int(contact[idx:, side].sum()))

    hand, finish = boundary(4), boundary(7)
    before_slot = first(contact[:, 3])
    stop = min(before_slot if before_slot is not None else total, boundary(6))
    pads = forces[:, :8].reshape(total, 2, 2, 2).max(axis=3)
    peak = pads.max(axis=2)
    slot_load = forces[:, 8:13].sum(axis=1)
    hold = pads[hand:stop, 1]
    # Exclude the first 100 ms of load redistribution for steady-force stats.
    steady = hold[round(.1/dt):]
    tail = board[finish:]
    xy, lo, hi, v, w, seated, vertical = board[-1]
    result = dict(
        mujoco=mj.__version__, physics_steps=total, timestep_s=dt, max_state_error=error,
        stages_control_step=reached, stage_mismatches=int((observed != stages).sum()),
        hand_step_matches=bool(reached.get(4, 0) == int(src['hand'])),
        first_belt_contact_s=timestamp(first(contact[:, 2])),
        first_slot_contact_s=timestamp(before_slot),
        arm_to_arm_contacts=cross_hits, non_board_contacts=sorted(unexpected),
        max_overlap_mm=round(penetration*1000, 5),
        peak_left_right_N=peak.max(axis=0).round(3).tolist(),
        peak_left_right_at_s=[timestamp(int(j)) for j in peak.argmax(axis=0)],
        peak_summed_normal_per_jaw_N=normal.max(axis=0).round(3).tolist(),
        peak_socket_N=round(float(slot_load.max()), 3),
        peak_socket_at_s=timestamp(int(slot_load.argmax())) if slot_load.max() else None,
        left_after_shared=recontacts(boundary(3), 0), right_after_seat=recontacts(boundary(6), 1),
        left_recontacts=int(contact[hand:, 0].sum()),
        right_carry_steps=len(hold), right_bilateral_misses=int((hold.min(axis=1) <= .04).sum()),
        right_carry_belt_hits=int(contact[hand:stop, 2].sum()),
        right_steady_median_per_finger_N=np.median(steady, axis=0).round(3).tolist() if len(steady) else None,
        right_steady_p95_per_finger_N=np.percentile(steady, 95, axis=0).round(3).tolist() if len(steady) else None,
        post_success_s=round(len(tail)*dt, 5), post_success_recontact_steps=int(contact[finish:, :2].any(axis=1).sum()),
        post_success_unseated_steps=int((tail[:, 5] == 0).sum()),
        post_success_no_floor_steps=int((~contact[finish:, 4]).sum()),
        post_success_moving_steps=int(((tail[:, 3] >= .012) | (tail[:, 4] >= .20)).sum()),
        final=dict(seated=bool(seated), floor_contact=bool(contact[-1, 4]),
                   xy_mm=round(float(xy)*1000, 5), z_mm=np.round([lo*1000, hi*1000], 5).tolist(),
                   tilt_deg=round(float(np.degrees(np.arccos(np.clip(vertical, -1., 1.)))), 5),
                   speed_mm_s=round(float(v)*1000, 6), omega_rad_s=round(float(w), 7),
                   pose_xyz_wxyz=state[28:35].tolist(), gripper_angles_rad=state[[8, 21]].tolist()),
        motion_all=motion(arms, dt*steps),
        motion_after_handoff=motion(arms[hand//steps:], dt*steps))
    return result


def run(folder):
    with np.load(folder/"audit.npz", allow_pickle=False) as src:
        result = replay(src)
    report = json.dumps(result, indent=2, allow_nan=False)
    (folder/"contacts.json").write_text(report+"\n")
    print(report)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    run(parser.parse_args().folder)
