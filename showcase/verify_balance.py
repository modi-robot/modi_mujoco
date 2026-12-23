"""Reintegrate frozen balance evaluations at 1 kHz, checking all contacts.

Run from the workspace root with the same MuJoCo build and train_robot.
The replay starts only from each seed, then submits archived policy actions
through the kinematic adapter. It never overrides the simulated qpos.
"""
import argparse
import json
from collections import Counter
from multiprocessing import get_context
from pathlib import Path

import mujoco as mj
import numpy as np

from balance import GOAL, RADIUS, Task

TASK = None
RECOMMENDED = [945331, 945351, 945365, 945383, 945306, 945363]


def init():
    global TASK
    TASK = Task()


def replay(file):
    s = TASK
    with np.load(file, allow_pickle=False) as source:
        seed = int(source['seed'])
        assert seed == int(file.stem)
        assert float(source['dt']) == s.dt
        action = source['actions']
        trace = source['qpos']
        ctrl = source['controls']
        meta = json.loads(str(source['info']))
    m, d = s.m, s.d
    s.reset(seed)
    assert len(trace) == len(action) + 1 and len(ctrl) == len(action)
    pos_err = float(np.max(np.abs(d.qpos - trace[0])))
    motor_err, penetration, deck_depth, weld_gap = 0., 0., 0., 0.
    joint_peak = 0.
    gap = 0.
    max_angle = 0.
    touching, physics_steps = 0, 0
    pairs, unexpected = Counter(), Counter()
    names = [m.geom(i).name for i in range(m.ngeom)]
    deck_ids = {m.geom('ball').id, m.geom('tray_deck').id}
    joints = np.r_[0:7, 13:20]
    wrists = np.array([m.body(name+'_4C2_base_link').id for name in 'LR'])
    poses = []
    loaded_heights = []
    for j, a in enumerate(action):
        s._apply(np.asarray(a))
        motor_err = max(motor_err, float(np.max(np.abs(d.ctrl - ctrl[j]))))
        for _ in range(s.substeps):
            mj.mj_step(m, d)
            physics_steps += 1
            joint_peak = max(joint_peak, float(np.max(np.abs(d.qvel[joints]))))
            in_contact = False
            for contact in d.contact:
                i, k = map(int, contact.geom)
                x,y = sorted([names[i], names[k]])
                pair = x+' / '+y
                pairs[pair] += 1
                penetration = max(penetration, -float(contact.dist))
                if {i,k} == deck_ids:
                    in_contact = True
                    deck_depth = max(deck_depth, -float(contact.dist))
                elif x == 'ball' and (y.startswith('tray_y') or y.startswith('tray_x')):
                    pass
                elif ((x.startswith('L_4C2_') and y == 'handle_1')
                      or (x.startswith('R_4C2_') and y == 'handle_-1')):
                    pass
                else:
                    unexpected[pair] += 1
            touching += int(in_contact)
            rot = s.tray.xmat.reshape(3,3)
            gap = max(gap, abs(float(rot[:,2] @ (s.ball.xpos-s.tray.xpos))-RADIUS))
        mj.mj_forward(m, d)
        pos_err = max(pos_err, float(np.max(np.abs(d.qpos-trace[j+1]))))
        r = s.tray.xmat.reshape(3,3)
        wrist_target = s.tray.xpos + np.array([[0,.325,.19],[0,-.325,.19]]) @ r.T
        weld_gap = max(weld_gap, float(np.linalg.norm(d.xpos[wrists]-wrist_target,axis=1).max()))
        max_angle = max(max_angle, float(np.degrees(np.arccos(np.clip(r[2,2],-1,1)))))
        loaded_heights.append(float(r[2,1]*.650))
        poses.append((s.ball.xpos-s.tray.xpos) @ r)
    p = np.vstack([trace[0,33:36]-trace[0,26:29],np.asarray(poses)])
    uv = np.rint(p[:,:2]*2000.)
    err = np.linalg.norm(uv,axis=1)*.0005
    v = np.linalg.norm(uv[3:]-uv[:-3],axis=1)*.0005/(3.*s.dt)
    last = slice(-48, None)
    held = bool(len(v)>=48 and np.all(v[last]<.035) and np.all(err[last]<GOAL)
                and np.all(np.abs(p[last,2]-RADIUS)<.001))
    valid = bool(pos_err < 1e-9 and motor_err < 1e-9 and not unexpected
                 and gap < .001 and penetration < .001 and weld_gap < .001 and held)
    return dict(seed=seed, controls=len(action), physics_steps=physics_steps,
                duration_seconds=len(action)*s.dt, verified=valid, success=bool(meta[-1]['success']),
                pose_error=pos_err, motor_command_error=motor_err, held_for_1_2s=held,
                penetration_mm=penetration*1000, deck_penetration_mm=deck_depth*1000,
                absolute_deck_gap_mm=gap*1000, wrist_weld_error_mm=weld_gap*1000,
                peak_joint_velocity_rad_s=joint_peak, peak_tilt_degrees=max_angle,
                deck_contact_steps=touching, contacts=dict(pairs), unexpected_contacts=dict(unexpected),
                start_xy_mm=(p[0,:2]*1000).tolist(), final_error_mm=float(err[-1]*1000),
                path_mm=float(np.linalg.norm(np.diff(p,axis=0),axis=1).sum()*1000),
                hand_height_difference_span_mm=float(np.ptp(loaded_heights)*1000),
                last_half_second_max_speed_mm_s=float(np.max(v[-20:])*1000))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--folder',type=Path,default=Path('var/showcase/balance01/sac/evaluation'))
    parser.add_argument('--output',type=Path,default=Path('var/showcase/balance_dev/verify.json'))
    parser.add_argument('--workers',type=int,default=4)
    args = parser.parse_args()
    files = sorted(args.folder.glob('*.npz'))
    if not files:
        raise ValueError('No evaluation data found')
    with get_context('spawn').Pool(args.workers,initializer=init) as pool:
        rows = list(pool.imap(replay,files))
    valid = [r for r in rows if r['verified'] and r['success']]
    keys = ('pose_error','motor_command_error','penetration_mm','deck_penetration_mm',
            'absolute_deck_gap_mm','wrist_weld_error_mm','peak_joint_velocity_rad_s',
            'peak_tilt_degrees','final_error_mm')
    summary = dict(mujoco=mj.__version__,count=len(rows),verified=len(valid),
                   seeds=[r['seed'] for r in rows if not r['verified']],
                   physics_steps=sum(r['physics_steps'] for r in rows),
                   surfaces=sorted({pair for r in rows for pair in r['contacts']}),
                   maxima={key:max(r[key] for r in rows) for key in keys},
                   selected=[seed for seed in RECOMMENDED if any(r['seed']==seed for r in valid)])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(dict(summary=summary,episodes=rows),indent=2))
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    main()
