"""Read-only 1 kHz physics audit of saved paired conveyor policy trials.

Recompute all actuator targets from the stored actions. Only the belt surface
velocities are driven. A position log is used strictly for comparison.
"""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from sorter import Task, SCALE, FEED


def prepare():
    global task
    task = Task()


def audit(path):
    with np.load(path) as f:
        seed = int(f['seed'])
        actions, positions, controls = f['actions'], f['qpos'], f['controls']
        result = json.loads(str(f['info']))[-1]
    t = task
    t.reset(seed)
    m, d = t.m, t.d
    error = np.max(abs(d.qpos-positions[0]))
    cmd_error = 0.
    pads = {}
    goods = {}
    for arm, side in enumerate('LR'):
        for jaw, finger in enumerate('lr'):
            for segment in '34':
                pads[m.geom(f'{side}_4C2_{finger}_{segment}').id] = (arm,jaw)
        goods[t.cargo[t.order[arm]]] = arm
    belt = [m.geom('surface_'+side).id for side in 'LR']
    liners = t.liner[np.arange(2),t.order]
    names = [m.geom(i).name or f'geom_{i}' for i in range(m.ngeom)]
    peak = np.zeros((2,2))
    pressure = []
    normal = np.zeros_like(peak)
    held = []
    coord = []
    anomalies = Counter()
    depths = Counter()
    impact = Counter()
    force = np.zeros(6)
    for k, a in enumerate(actions):
        t.cmd += t.dt*SCALE*np.clip(a.reshape(2,4),-1.,1.)
        t.cmd = np.clip(t.cmd,[.175,-.55,.519,.01],[.406,.55,.666,.405])
        for arm, solver in enumerate(t.ik):
            q = d.ctrl[arm*8:arm*8+7]
            q[:] = solver.solve(q,t.cmd[arm,:3],t.R[arm],3)
            d.ctrl[arm*8+7] = t.cmd[arm,3]
        cmd_error = max(cmd_error,float(abs(d.ctrl-controls[k]).max()))
        d.qvel[26:28] = t.freq
        for _ in range(t.substeps):
            mj.mj_step(m,d)
            normal.fill(0.)
            for h,c in enumerate(d.contact):
                a,b = c.geom
                if a not in goods:
                    a,b=b,a
                arm = goods.get(a)
                if arm is not None and b in pads and pads[b][0] == arm:
                    group = 'finger'
                elif arm is not None and b == belt[arm]:
                    group = 'belt'
                elif arm is not None and b == liners[arm]:
                    group = 'liner'
                elif arm is not None and names[b].startswith('geom_'):
                    group = 'wall'
                else:
                    group = 'other'
                    anomalies[f'{names[a]}-{names[b]}'] += 1
                depths[group] = max(depths[group],-c.dist*1000.)
                mj.mj_contactForce(m,d,h,force)
                impact[group] = max(impact[group],force[0])
                if group == 'finger':
                    normal[pads[b]] += force[0]
            np.maximum(peak,normal,out=peak)
            pressure.append(normal.copy())
            held.append((normal.min(axis=1)>.02).copy())
            coord.append(d.qpos[28:].reshape(2,7).copy())
        d.mocap_pos[:,0] = .42-d.qpos[26:28]%.04
        error = max(error,abs(d.qpos-positions[k+1]).max())
    coord = np.array(coord)[:,t.order]
    held = np.array(held)
    grip_gaps = []
    for mask in held.T:
        active = np.flatnonzero(mask)
        grip_gaps.append(int((~mask[active[0]:active[-1]+1]).sum()) if len(active) else -1)
    q = positions[:,np.r_[0:7,13:20]]
    contact = np.flatnonzero(held.all(axis=1))
    tilt = np.degrees(np.arccos(np.clip(1.-2.*np.square(coord[:,:,4:6]).sum(axis=2),-1,1)))
    z = coord[:,:,2]
    pressure = np.array(pressure)
    elevated = z > FEED+.070
    skip = np.logical_and(elevated,~held).sum(axis=0)
    lost = np.logical_and(elevated,pressure.max(axis=2)<=.02).sum(axis=0)
    interruptions = []
    for mask in (elevated & ~held).T:
        changes=np.flatnonzero(np.diff(np.r_[0,mask.astype(int),0]))
        interruptions.append(int(np.diff(changes)[::2].max(initial=0)))
    simultaneously = held.all(axis=1)
    edges = np.flatnonzero(np.diff(np.r_[0, simultaneously.astype(int), 0]))
    longest = np.diff(edges)[::2].max(initial=0)
    final = np.linalg.norm(t.positions()[:,:2] - t.goal[:,:2],axis=1)
    final_speed = np.linalg.norm(d.qvel[28:].reshape(2,6)[:,:3],axis=1)
    return dict(seed=seed,red_left=result['red_left'],success=result['success'],
                qpos_error=float(error),ctrl_error=cmd_error,steps=len(coord),
                unexpected=dict(anomalies),overlap_mm=dict(depths),max_overlap_mm=max(depths.values()),
                peak_contact_N=dict(impact),peak_per_finger_N=peak.tolist(),max_finger_N=float(peak.max()),
                grip_gap_steps=grip_gaps,simultaneous_grip_s=len(contact)*m.opt.timestep,
                elevated_grip_gap_steps=skip.tolist(), continuous_grip_s=float(longest*m.opt.timestep),
                longest_single_jaw_gap_ms=interruptions, lost_both_jaws_ms=lost.tolist(),
                in_flight_max_N=float(pressure[elevated].max()),in_flight_max_tilt_deg=float(tilt[elevated].max()),
                in_flight_mean_N=float(pressure[elevated].mean()),
                max_tilt_deg=float(tilt.max()),end_tilt_deg=tilt[-1].tolist(),
                end_center_error_mm=(1000.*final).tolist(),end_speed_mm_s=(1000.*final_speed).tolist(),
                lift_mm=((z.max(axis=0)-FEED-.03)*1000).tolist(),
                arm_accel_rms=float(np.sqrt(np.mean(np.diff(q,n=2,axis=0)**2))/t.dt**2),
                action_change_rms=float(np.sqrt(np.mean(np.diff(actions,axis=0)**2))))


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--jobs',type=int,default=6)
    args = p.parse_args()
    files = sorted(args.folder.glob('*.npz'))
    with ProcessPoolExecutor(args.jobs,initializer=prepare) as pool:
        rows = list(pool.map(audit,files))
    stats = dict(count=len(rows),mujoco=mj.__version__,steps=sum(x['steps'] for x in rows),
                 peak_depth_mm=max(x['max_overlap_mm'] for x in rows),
                 peak_force_per_finger_N=max(x['max_finger_N'] for x in rows),
                 unexpected=sum(bool(x['unexpected']) for x in rows),
                 grip_gap=sum(any(x['grip_gap_steps']) for x in rows),
                 elevated_gap=sum(any(x['elevated_grip_gap_steps']) for x in rows),
                 lost_both_jaws=sum(any(x['lost_both_jaws_ms']) for x in rows),
                 longest_single_jaw_gap_ms=max(max(x['longest_single_jaw_gap_ms']) for x in rows),
                 max_qpos_error=max(x['qpos_error'] for x in rows),
                 max_ctrl_error=max(x['ctrl_error'] for x in rows))
    print(stats)
    args.output.write_text(json.dumps(dict(summary=stats,trials=rows),indent=2))
