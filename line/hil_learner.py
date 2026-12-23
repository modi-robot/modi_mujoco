"""LeRobot SAC learner for a local MuJoCo actor. Consume immutable transition packets."""
import argparse
from copy import deepcopy
from pathlib import Path
import time
import json
import math
import pyarrow.parquet as pq
import numpy as np
import torch
import lerobot
from hil_sac import (DemoSAC, memory, add, OnlineOfflineMixer, warmup, save_actor,
                     load_actor, OBS_STATE)


def read_dataset(root):
    # LeRobot v3.0. Explicit next states avoid crossing episode boundaries.
    files=sorted((root/'data').glob('chunk-*/*.parquet'))
    table=pq.read_table(files)
    fields=[OBS_STATE,'action','next.reward','next.observation.state','next.done']
    cols=[torch.tensor(np.asarray(table[k].to_pylist()),dtype=torch.float32) for k in fields]
    assert len(np.unique(table['episode_index'].to_numpy()))==20 and cols[-1].sum()==20
    assert torch.allclose(cols[3][:,48:64],cols[1])
    return cols

def write_json(path,data):
    temp=path.with_suffix('.part')
    temp.write_text(json.dumps(data,allow_nan=False))
    temp.replace(path)

def run(args):
    torch.manual_seed(34492)
    out=args.out
    out.mkdir(exist_ok=True,parents=True)
    queue=out/'inbox'
    queue.mkdir(exist_ok=True)
    archive=out/'online'
    archive.mkdir(exist_ok=True)
    device=args.device
    alg=DemoSAC(device)
    x,u,r,y,d=read_dataset(args.demos)
    offline=memory(130000,device)
    online=memory(120000,device)
    manual=memory(20000,device)
    alg.manual=manual
    for t in zip(x,u,r,y,d):
        add(offline,*t)
    if not (out/'bc.pt').exists():
        warmup(alg,x,u,out,3600,device)
    load_actor(out/'bc.pt',alg.policy)
    alg.prior=deepcopy(alg.policy).eval().requires_grad_(False)
    reference=out/'reference.pt'
    if reference.exists():
        load_actor(reference,alg.prior)
    updates=seen=human=0
    ck=out/'train.pt'
    if ck.exists():
        data=torch.load(ck,map_location=device,weights_only=True)
        # LeRobot keeps the actor and encoders outside SACAlgorithm.state_dict.
        if 'policy' in data:
            alg.policy.load_state_dict(data['policy'])
        else:
            load_actor(out/'latest.pt',alg.policy)
        alg.load_state_dict(data['model'],device=device)
        for name,opt in alg.optimizers.items():
            opt.load_state_dict(data['optimizers'][name])
        updates=int(data['updates'])
        alg._optimization_step=updates
        if args.reanchor:
            load_actor(reference if reference.exists() else out/'bc.pt',alg.policy)
            alg.optimizers['actor'].state.clear()
        for group in alg.optimizers['actor'].param_groups:
            group['lr']=alg.config.actor_lr
    def ingest(path):
        nonlocal seen,human
        with np.load(path,allow_pickle=False) as z:
            a=[torch.from_numpy(z[k]) for k in ['obs','action','reward','next_obs','done','truncated','human']]
        for x1,act,rew,x2,done,cut,h in zip(*a):
            add(online,x1,act,rew,x2,done,cut)
            seen+=1
            if bool(h):
                add(offline,x1,act,rew,x2,done,cut)
                add(manual,x1,act,rew,x2,done,cut)
                human+=1
    for f in sorted(archive.glob('*.npz')):
        ingest(f)
    mix=OnlineOfflineMixer(online,offline,.5)
    stream=iter(lambda:mix.sample(256),None)
    loss=0.
    def report():
        info=dict(lerobot=lerobot.__version__,device=device,demo_steps=len(x),online_steps=seen,
                  human_steps=human,updates=updates,loss=loss,imitation_loss=alg.last_bc,
                  alpha=alg.temperature,online_ratio=.5,stamp=time.time())
        write_json(out/'learner.json',info)
        return info
    def checkpoint():
        tmp=ck.with_suffix('.part')
        torch.save(dict(model=alg.state_dict(),policy=alg.policy.state_dict(),updates=updates,
                   optimizers={k:v.state_dict() for k,v in alg.optimizers.items()}),tmp)
        tmp.replace(ck)
    def push():
        save_actor(out/'latest.pt',alg.policy,updates,human_steps=human,source_steps=seen)
    push()
    print('READY',report(),flush=True)
    target=updates
    last=time.monotonic()
    while not (out/'STOP').exists() and updates<args.limit:
        for file in sorted(queue.glob('*.npz')):
            old=seen
            ingest(file)
            file.replace(archive/file.name)
            target+=seen-old
        if seen>=128 and updates<target:
            stats=alg.update(stream)
            loss=float(stats.losses['loss_critic'])
            if not math.isfinite(loss):raise FloatingPointError(stats)
            updates+=1
            if updates%50==0: push()
            if updates%100==0:
                row=report()
                with (out/'metrics.jsonl').open('a') as f: f.write(json.dumps(row)+'\n')
                if updates%500==0:
                    checkpoint()
                    print(row,flush=True)
                if updates%2500==0:
                    save_actor(out/f'actor_{updates:06d}.pt',alg.policy,updates,human_steps=human)
        else:
            time.sleep(.02)
        if time.monotonic()-last>.4:
            report()
            last=time.monotonic()
    push()
    checkpoint()
    write_json(out/'finished.json',report())
    print('END',report(),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--demos',type=Path,default=Path('var/mjline/expert_lerobot20'))
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--limit',type=int,default=200000)
    p.add_argument('--reanchor',action='store_true',help='Restore the BC actor, keep trained twin critics and replay.')
    run(p.parse_args())
