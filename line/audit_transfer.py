"""Replay saved actuator inputs at the physics rate to independently audit a clip."""
import argparse
from pathlib import Path
import json
import mujoco as mj
import numpy as np
from env import instrument


def run(folder):
    src = np.load(folder/"audit.npz", allow_pickle=False)
    m = instrument()
    d = mj.MjData(m)
    steps = round(.018/m.opt.timestep)
    spec = mj.mjtState.mjSTATE_FULLPHYSICS
    previous = src["initial"].copy()
    state = previous.copy()
    error = penetration = 0.
    left_hits = cross_hits = surface_hits = right_misses = 0
    max_pad = 0.
    peak_ms = 0
    peaks = np.zeros(2)
    hand = int(src['hand'])
    after = 0
    n = 0
    unexpected = set()
    for i, (ctrl, recorded) in enumerate(zip(src['control'], src['states'])):
        mj.mj_resetData(m, d)
        mj.mj_setState(m, d, previous, spec)
        d.qvel[26] = float(src['speed'])
        d.mocap_pos[0] = src['slot']
        d.ctrl[:] = ctrl
        for _ in range(steps):
            mj.mj_step(m, d)
            n += 1
            left, right, support = False, set(), False
            for c in d.contact:
                a, b = (m.geom(int(g)).name for g in c.geom)
                penetration = max(penetration, -float(c.dist))
                if a.startswith('R_') and b.startswith('L_') or b.startswith('R_') and a.startswith('L_'):
                    cross_hits += 1
                if 'board' in (a,b):
                    other = b if a=='board' else a
                    if other.startswith('L_'):
                        left = True
                    if other.startswith('R_4C2_') and other[-1] in '34':
                        right.add(other.split('_')[2])
                    if other == 'belt' or other.startswith('slot_'):
                        support = True
                else:
                    unexpected.add((a, b))
            if i >= hand and hand:
                after += 1
                left_hits += int(left)
                right_misses += int(len(right) < 2)
                surface_hits += int(support)
            pads = d.sensordata[14:38].reshape(8, 3)
            forces = np.linalg.norm(pads, axis=1).reshape(2,4).max(axis=1)
            peaks = np.maximum(peaks, forces)
            if forces.max() > max_pad:
                max_pad, peak_ms = float(forces.max()), n
        mj.mj_getState(m, d, state, spec)
        error = max(error, float(np.abs(state-recorded).max()))
        previous[:] = state
    result = dict(mujoco=mj.__version__, physics_steps=n, max_state_error=error,
                  post_handoff_steps=after, left_recontacts=left_hits,
                  right_bilateral_misses=right_misses, support_hits=surface_hits,
                  arm_to_arm_contacts=cross_hits, non_board_contacts=sorted(unexpected),
                  peak_pad_N=round(max_pad, 3), peak_at_ms=peak_ms,
                  peak_left_right_N=peaks.round(3).tolist(), max_overlap_mm=round(1000*penetration, 4))
    print(result)
    (folder/"contacts.json").write_text(json.dumps(result)+"\n")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    run(parser.parse_args().folder)
