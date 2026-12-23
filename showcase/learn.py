"""Offline warm-up, then online demonstration-regularized LeRobot SAC."""
import argparse
from importlib import import_module
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from actor import policy,mean,save,OBS_STATE,ACTION,Player,checksum


def write(path,data):
    temp=path.with_suffix('.new')
    temp.write_text(json.dumps(data,allow_nan=False,ensure_ascii=False))
    temp.replace(path)


def demonstrations(folder):
    meta=json.loads((folder/'demo.json').read_text())
    assert meta['verified'] and meta['successes']==20 and meta['attempts']==20
    table=pq.read_table(sorted((folder/'lerobot/data').glob('chunk-*/*.parquet')))
    cols=[np.asarray(table[k].to_pylist(),dtype='f') for k in
          (OBS_STATE,ACTION,'next.observation.state','next.reward','next.done')]
    assert np.unique(table['episode_index']).size==20 and cols[-1].sum()==20
    return meta['task'],cols


def warmup(net,task,data,meta,steps,device):
    optimizer=torch.optim.Adam(net.get_optim_params()['actor'],lr=.00085)
    x=torch.tensor(data[0],device=device)
    y=torch.tensor(data[1],device=device)
    x=((x-meta['center'].to(device))/meta['scale'].to(device)).clip(-5,5)
    noise=torch.full((x.shape[1],),.012,device=device)
    if task=='sorter':
        noise[8:12]=noise[23:27]=.12
    if task=='drawer':
        noise[-3:]=.08
        if meta.get('grip',False):
            noise[:12]=.003
            noise[-3:]=.16
    for j in range(1,steps+1):
        if j in (steps//2,steps*4//5):
            for g in optimizer.param_groups: g['lr']*=.28
        idx=torch.randint(len(x),(256,),device=device)
        obs=x[idx]
        diff=mean(net,obs+noise*torch.randn_like(obs))-y[idx]
        loss=diff.square().mean()
        if meta.get('grip',False):
            # Predict even small velocities accurately to avoid accumulating jaw drift.
            loss=loss+.65*diff[:,-1].abs().mean()*.18
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if j%500==0 or j==steps: print('BC',j,round(loss.item(),8),flush=True)


def validate(task,ck,count=5):
    a=Player(ck)
    results=[]
    for seed in range(39110,39110+count):
        x=task.reset(seed)
        ret=0.
        for t in range(task.horizon):
            x,r,done,info=task.step(a(x))
            ret+=r
            if done:break
        results.append((int(info['success']),int(info['stage']),round(ret,3),t+1))
    print('validation',ck.name,results,flush=True)
    return dict(updates=a.meta['updates'],success=sum(r[0] for r in results),
                total=count,mean_return=float(np.mean([r[2] for r in results])),trials=results)


def bootstrap(args):
    torch.manual_seed(args.seed)
    device=args.device
    out=args.run
    out.mkdir(exist_ok=False,parents=True)
    name,data=demonstrations(out.parent)
    task=import_module(name).Task()
    nx=data[0].shape[1]
    meta=dict(task=name,updates=0,center=torch.tensor(data[0].mean(0)),
              scale=torch.tensor(np.maximum(data[0].std(0),args.floor)),
              dim=task.dim,seed=args.seed,bc_steps=args.bc,grip=args.grip,environment=checksum(name+'.py'),
              rig=checksum('rig.py'))
    net=policy(nx,task.dim,device)
    print(name,device,nx,task.dim,'steps',len(data[0]),flush=True)
    warmup(net,name,data,meta,args.bc,device)
    save(net,out/'bc.pt',meta)
    save(net,out/'latest.pt',meta)
    res=validate(task,out/'bc.pt')
    write(out/'baseline.json',res)


def parse():
    p=argparse.ArgumentParser()
    p.add_argument('run',type=Path)
    p.add_argument('--seed',type=int,default=8703)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--bc',type=int,default=3000)
    p.add_argument('--floor',type=float,default=.085)
    p.add_argument('--grip',action='store_true')
    return p.parse_args()

if __name__=='__main__':
    bootstrap(parse())
