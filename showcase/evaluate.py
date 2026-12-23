"""Held-out, deterministic policy rollouts. No demonstration code, keyboard or noise."""
import argparse
import json
from pathlib import Path
from importlib import import_module
import multiprocessing as mp
from collections import Counter
import numpy as np
import torch
from actor import Player,checksum


def disable_teacher(*args):
    raise RuntimeError('Teacher forbidden in evaluation')


def worker():
    global task
    module=import_module(player.meta['task'])
    module.Task.expert=disable_teacher
    task=module.Task()


def evaluate(seed):
    x=task.reset(seed)
    data=task.d
    states=[data.qpos.copy()]
    mocap=[data.mocap_pos.copy()]
    rows=[]
    info_log=[]
    deepest=0.
    for k in range(task.horizon):
        a=player(x)
        y,r,done,info=task.step(a)
        info_log.append(info)
        rows.append((x.copy(),a.copy(),r,int(info['stage']),data.ctrl.copy()))
        states.append(data.qpos.copy())
        mocap.append(data.mocap_pos.copy())
        if data.ncon: deepest=max(deepest,float(-data.contact.dist.min()))
        x=y
        if done:break
    assert done
    cols=dict(zip(('observations','actions','rewards','stages','controls'),map(np.array,zip(*rows))))
    assert np.isfinite(states).all() and np.isfinite(cols['actions']).all()
    np.savez_compressed(folder/f'{seed}.npz',qpos=states,mocap=mocap,dt=task.dt,**cols,
                        info=json.dumps(info_log,default=lambda x:x.item()),seed=seed)
    motion=float(np.mean(np.diff(cols['actions'],axis=0)**2))
    return dict(seed=seed,frames=len(rows),duration=round(len(rows)*task.dt,4),
                reward=round(float(cols['rewards'].sum()),5),peak_depth_mm=round(deepest*1000,5),
                action_change=round(motion,7),**info)


def choose(directory):
    valid=[]
    for p in directory.glob('actor_*.json'):
        d=json.loads(p.read_text())
        valid.append(((d['success']/d['total'],d['mean_return'],d['updates']),p.with_suffix('.pt')))
    return max(valid)[1]


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('run',type=Path)
    p.add_argument('--seed',type=int,default=945300)
    p.add_argument('--count',type=int,default=100)
    p.add_argument('--jobs',type=int,default=5)
    p.add_argument('--output',default='evaluation')
    p.add_argument('--checkpoint')
    a=p.parse_args()
    torch.set_num_threads(1)
    ck=a.run/a.checkpoint if a.checkpoint else choose(a.run)
    folder=a.run/a.output
    folder.mkdir(exist_ok=False)
    player=Player(ck)
    name=player.meta['task']
    assert checksum(name+'.py')==player.meta['environment'] and checksum('rig.py')==player.meta['rig']
    print('Frozen',ck,checksum(ck),flush=True)
    with mp.get_context('fork').Pool(a.jobs,initializer=worker) as pool:
        tests=list(pool.imap(evaluate,range(a.seed,a.seed+a.count),chunksize=2))
    success=sum(t['success'] for t in tests)
    result=dict(task=name,checkpoint=ck.name,sha256=checksum(ck),updates=player.meta['updates'],
                expert_at_inference=False,human_at_inference=False,exploration=False,
                human_steps=player.meta['human_steps'] if 'human_steps' in player.meta else 0,
                success=success,total=a.count,first_seed=a.seed,
                average_return=round(float(np.mean([t['reward'] for t in tests])),3),
                final_stages=dict(Counter(t['stage'] for t in tests)),
                max_contact_depth_mm=max(t['peak_depth_mm'] for t in tests))
    print(result,flush=True)
    result['trials']=tests
    (folder/'report.json').write_text(json.dumps(result,indent=2,default=lambda x:x.item()))
