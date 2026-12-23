"""对留出测试的策略逐物理步复算。原始数据只用于比对，不能写回机械臂或物体。"""
import argparse
import json
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch
import numpy as np
import mujoco as mj
from joint import Player, digest, environment, write, torch


def init(name, weights):
    global task, actor, scene, sha
    scene = name
    task = environment(name)
    actor = Player(weights)
    sha = digest(weights)
    assert not np.any(task.m.eq_type == mj.mjtEq.mjEQ_WELD)
    assert abs(task.m.opt.timestep-.001) < 1.e-10


def one(path):
    with np.load(path, allow_pickle=False) as rec:
        assert str(rec['sha256']) == sha
        seed = int(rec['seed'])
        actions, controls, poses = rec['actions'], rec['controls'], rec['qpos']
        rewards, passed = rec['rewards'], bool(rec['success'])
    m, d = task.m, task.d
    x = task.reset(seed)
    qerr = float(abs(poses[0]-d.qpos).max())
    dt = round(task.dt/.001)
    n = dt * len(actions)
    loads = np.zeros((n,4))
    slip = np.zeros((n,2),bool)
    force = np.empty(6)
    pad = {}
    for arm, side in enumerate('LR'):
        for index, finger in enumerate('lr'):
            for link in '34':
                pad[m.geom(f'{side}_4C2_{finger}_{link}').id] = 2*arm+index
    raw = mj.mj_step
    i = 0
    depth = 0.
    pair = ''
    slide_start = d.qpos[-1]
    if scene == 'balance':
        from j_balance import CENTER
    if scene == 'sorter':
        from sorter import FEED

    def integrate(model, data, nstep=1):
        nonlocal i, depth, pair
        for _ in range(nstep):
            raw(model, data)
            for j,c in enumerate(data.contact):
                a,b = map(int,c.geom)
                if -1000.*c.dist > depth:
                    depth = float(-1000.*c.dist)
                    pair = '/'.join(m.geom(g).name or f'#{g}' for g in (a,b))
                if a not in pad:
                    a,b = b,a
                if a not in pad:
                    continue
                jaw = pad[a]
                if scene == 'drawer' and b != task._handle:
                    continue
                if scene == 'sorter' and task.lanes.get(b) != jaw//2:
                    continue
                if scene == 'balance' and tuple(sorted([a,b])) not in task.pad_pairs:
                    continue
                mj.mj_contactForce(m, d, j, force)
                loads[i,jaw] += force[0]
            if scene == 'drawer':
                slip[i,0] = slide_start+.006 < d.qpos[-1] < .150 and loads[i,:2].max() <= .02
            elif scene == 'sorter':
                z = d.qpos[28:].reshape(2,7)[task.order,2]
                slip[i] = (z > FEED+.070) & (loads[i].reshape(2,2).max(axis=1) <= .02)
            else:
                slip[i] = (d.qpos[28] > CENTER[2]+.04) & (loads[i].reshape(2,2).max(axis=1) <= .02)
            i += 1

    aerr = cerr = rerr = 0.
    with patch.object(mj, 'mj_step', integrate):
        for k in range(len(actions)):
            a = actor(x)
            x, r, done, info = task.step(a)
            assert done == (k+1 == len(actions))
            aerr = max(aerr, float(abs(actions[k]-a).max()))
            qerr = max(qerr, float(abs(poses[k+1]-d.qpos).max()))
            cerr = max(cerr, float(abs(controls[k]-d.ctrl).max()))
            rerr = max(rerr, float(abs(rewards[k]-r)))
    assert i == n and max(qerr, cerr, aerr, rerr) < 1.e-6 and passed == info['success']
    edges = np.flatnonzero(np.diff(np.r_[0,slip.any(axis=1).astype(int),0]))
    return dict(seed=seed, success=passed, physics_steps=n, peak_N=float(loads.max()),
                depth_mm=depth, deepest_pair=pair, longest_gap_ms=int(np.diff(edges)[::2].max(initial=0)),
                action_error=aerr, control_error=cerr, state_error=qerr, reward_error=rerr)


def audit(task_path, folder, workers):
    report = json.loads((folder/'summary.json').read_text())
    ck = task_path/report['checkpoint']
    assert digest(ck) == report['sha256']
    files = [folder/f'{seed}.npz' for seed in range(950000,950100)]
    with get_context('fork').Pool(workers, init, (task_path.name,ck)) as pool:
        results = list(pool.imap(one, files, chunksize=2))
    good = [r for r in results if r['success']]
    assert len(good) == report['success']
    stats = dict(task=task_path.name, checkpoint=ck.name, sha256=report['sha256'],
                 trials=len(results), success=len(good), welds=0,
                 total_physics_steps=sum(r['physics_steps'] for r in results),
                 no_gap_among_successes=sum(r['longest_gap_ms']==0 for r in good))
    for field in ['peak_N','depth_mm','longest_gap_ms','action_error','state_error','control_error','reward_error']:
        stats['max_'+field] = max(r[field] for r in results)
        stats['success_max_'+field] = max((r[field] for r in good), default=None)
    print(stats,flush=True)
    write(folder/'contacts_1ms.json',dict(summary=stats,results=results))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('task_path',type=Path)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--smoke',action='store_true')
    args = p.parse_args()
    torch.set_num_threads(1)
    root = args.task_path
    if args.smoke:
        s = json.loads((root/'eval/latest.json').read_text())
        ck = root/s['checkpoint']
        init(root.name,ck)
        print(one(root/'eval'/ck.stem/'sample.npz'),flush=True)
    else:
        audit(root,root/'final/best',args.workers)
