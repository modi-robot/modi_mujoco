"""Audit a frozen drawer evaluation by re-integrating its actions at 1 kHz.

The environment's controller, scores and termination checks are left intact.
In each worker, the wrapper expands its mj_step(nstep=N) to N calls so that
contacts between decision frames are measured too. No state is overwritten
after reset. Saved joint positions and motor targets are comparison data only.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np

from drawer import Task, HEIGHT


def prepare():
    global task
    task = Task()


def longest(mask):
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
    return int(np.diff(edges)[::2].max(initial=0))


def rms(samples):
    return float(np.sqrt(np.mean(np.square(samples))))


def replay(path):
    with np.load(path, allow_pickle=False) as record:
        seed = int(record['seed'])
        actions, positions, controls = record['actions'],record['qpos'],record['controls']
        observations = record['observations']
        rewards, stages = record['rewards'], record['stages']
        saved = json.loads(str(record['info']))[-1]
    t = task
    obs = t.reset(seed)
    m,d = t.m,t.d
    assert len(positions)==len(actions)+1 and len(actions)==len(controls)
    assert not np.any(m.actuator_trnid[:,0]==m.joint('slide').id)
    dt = m.opt.timestep
    start = float(d.qpos[-1])
    qerr = float(abs(positions[0]-d.qpos).max())
    cerr = rerr = oerr = 0.
    contacts = np.zeros((len(actions)*t._nstep,2))
    slide = np.zeros(len(contacts))
    wall_hits = Counter()
    sample = 0
    depth = 0.
    force = np.empty(6)
    single_step = mj.mj_step

    def integrate(model, data, nstep):
        nonlocal sample, depth
        for _ in range(nstep):
            single_step(model, data)
            slide[sample] = data.qpos[-1]
            for i,c in enumerate(data.contact):
                a,b = map(int,c.geom)
                depth = max(depth, -1000.*float(c.dist))
                if a==t._handle:
                    a,b=b,a
                if b==t._handle and a in t._pads:
                    mj.mj_contactForce(model,data,i,force)
                    contacts[sample,t._pads.index(a)] += force[0]
                else:
                    pair = '/'.join(model.geom(g).name or f'geom_{g}' for g in (a,b))
                    wall_hits[pair] += 1
            sample += 1

    mismatch = 0
    with patch.object(mj,'mj_step',integrate):
        for k,a in enumerate(actions):
            oerr = max(oerr,float(abs(obs-observations[k]).max()))
            obs,r,done,info = t.step(a)
            mismatch += int(info['stage'] != stages[k])
            qerr = max(qerr,float(abs(positions[k+1]-d.qpos).max()))
            cerr = max(cerr,float(abs(controls[k]-d.ctrl).max()))
            rerr = max(rerr,float(abs(rewards[k]-r)))
            assert bool(done)==(k==len(actions)-1)
    assert sample==len(contacts)
    assert info['success']==saved['success']
    bilateral = contacts.min(axis=1)>.2
    touch = contacts.max(axis=1)>.02
    # Ignore initial squeeze and final release when checking retained grasp.
    moving = (slide>start+.006)&(slide<.150)
    active = np.flatnonzero(bilateral)
    both_span = float((slide[active[-1]]-slide[active[0]])*1000) if active.size else 0.
    draw = np.diff(positions[:,-1])
    arm = positions[:,:7]
    retreat = float((t.tcp()[2]-HEIGHT)*1000)
    verified = (qerr<1.e-8 and cerr<1.e-8 and oerr<1.e-8 and rerr<1.e-8 and not mismatch
                and not wall_hits and info['success'] and active.size>0
                and not (moving&~touch).any() and not touch[-1] and retreat>72.
                and slide[-1]>.15 and abs(d.qvel[-1])<.015)
    return dict(seed=seed,steps=sample,success=bool(info['success']),verified=bool(verified),
                qpos_error=qerr,ctrl_error=cerr,observation_error=oerr,reward_error=rerr,
                stage_mismatches=mismatch,unexpected=dict(wall_hits),depth_mm=depth,
                peak_per_finger_N=contacts.max(axis=0).tolist(),max_finger_N=float(contacts.max()),
                initial_open_mm=1000*start,final_open_mm=float(slide[-1]*1000),
                displacement_mm=float((slide[-1]-start)*1000),
                first_last_bilateral_span_mm=both_span,held_progress_mm=info['bilateral_mm'],
                bilateral_s=float(bilateral.sum()*dt),longest_bilateral_s=longest(bilateral)*dt,
                pull_samples=int(moving.sum()),pull_bilateral_samples=int((moving&bilateral).sum()),
                pull_bilateral_ratio=float((moving&bilateral).sum()/max(moving.sum(),1)),
                pull_longest_bilateral_gap_ms=1000*dt*longest(moving&~bilateral),
                pull_no_contact_ms=float((moving&~touch).sum()*1000*dt),
                final_clearance_mm=retreat,final_slide_speed_mm_s=float(d.qvel[-1]*1000),
                duration_s=sample*dt,backtracking_mm=float(-1000*draw[draw<0].sum()),
                acceleration_rms_rad_s2=rms(np.diff(arm,n=2,axis=0))/t.dt**2,
                action_change_rms=rms(np.diff(actions,axis=0)))


def verify(folder,output,jobs):
    report = json.loads((folder/'report.json').read_text())
    assert report['task']=='drawer'
    assert sha256((folder.parent/report['checkpoint']).read_bytes()).hexdigest()==report['sha256']
    seeds = [row['seed'] for row in report['trials']]
    assert len(set(seeds))==len(seeds)==report['total']
    paths = [folder/f'{seed}.npz' for seed in seeds]
    with ProcessPoolExecutor(jobs,initializer=prepare) as pool:
        rows=list(pool.map(replay,paths))
    assert [r['seed'] for r in rows]==seeds
    best = [r for r in rows if r['verified']]
    # Prefer smooth movement, low peak force and a consistent bilateral grasp.
    def key(r):
        return (r['acceleration_rms_rad_s2'] + 5.*r['action_change_rms']
                + .018*r['max_finger_N'] + (1.-r['pull_bilateral_ratio'])
                + .02*r['pull_longest_bilateral_gap_ms'] + .02*r['backtracking_mm'])
    def span(field):
        values=[r[field] for r in rows]
        return [min(values),float(np.median(values)),max(values)]
    stats = dict(task='drawer',mujoco=mj.__version__,checkpoint=report['checkpoint'],
                 sha256=report['sha256'],count=len(rows),successes=sum(r['success'] for r in rows),
                 verified=len(best),physics_steps=sum(r['steps'] for r in rows),
                 max_qpos_error=max(r['qpos_error'] for r in rows),
                 max_ctrl_error=max(r['ctrl_error'] for r in rows),
                 max_observation_error=max(r['observation_error'] for r in rows),
                 max_reward_error=max(r['reward_error'] for r in rows),
                 stage_mismatches=sum(r['stage_mismatches'] for r in rows),
                 unexpected_trials=sum(bool(r['unexpected']) for r in rows),
                 lost_both_during_pull=sum(r['pull_no_contact_ms']>0 for r in rows),
                 pull_definition='after 6 mm of travel until 150 mm opening',
                 bilateral_threshold_N=.20,contact_threshold_N=.02,
                 peak_depth_mm=max(r['depth_mm'] for r in rows),
                 peak_force_per_finger_N=max(r['max_finger_N'] for r in rows),
                 min_median_max={field:span(field) for field in (
                    'final_open_mm','displacement_mm','held_progress_mm','max_finger_N',
                    'pull_bilateral_ratio','pull_longest_bilateral_gap_ms','duration_s',
                    'bilateral_s','final_clearance_mm','acceleration_rms_rad_s2')},
                 suggested_seeds=[r['seed'] for r in sorted(best,key=key)[:5]])
    output.parent.mkdir(parents=True,exist_ok=True)
    tmp = output.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(**stats,trials=rows),indent=2,allow_nan=False))
    tmp.replace(output)
    print(json.dumps(stats,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--jobs',type=int,default=5)
    args=parser.parse_args()
    verify(args.folder,args.output,args.jobs)
