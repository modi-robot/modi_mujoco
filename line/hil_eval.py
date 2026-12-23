"""Deterministic LeRobot policy test. No expert, keyboard, scripted motion or demo reset."""
from pathlib import Path
import argparse
import time
import json
import os
import subprocess
import sys
import torch
import numpy as np
from env import LineTask
from hil_sac import make_actor,load_actor,predict
from audit_assembly import replay

@torch.no_grad()
def test(weights,out,n,seed,threads):
    out.mkdir(exist_ok=True,parents=True)
    actor=make_actor('cpu').eval()
    meta=load_actor(weights,actor)
    torch.manual_seed(seed)
    env=LineTask(n,'cpu',0,threads)
    env.record_peaks=True
    env.restart(env.row,1.)
    start=env.states.copy()
    slot=env.slot.numpy().copy()
    speed=env.belt_v.numpy()[:,0].copy()
    best=np.zeros(n,int)
    end=np.zeros(n,int)
    peak=np.zeros((n,3))
    nearest=np.ones(n)
    hits=np.zeros(n,bool)
    trace=[];ctrl=[];states=[];actions=[];observations=[]
    for k in range(1,821):
        obs=env.observe()
        a=predict(actor,obs)
        rew,done,cut,_=env.step(a)
        active=end==0
        stage=env.stage.numpy()
        pad,mnt,belt=env.contact_forces()
        v=(env.ends()-env.slot[:,None]-env.inserts).numpy()*1000
        xy=np.linalg.norm(v[:,:,:2],axis=2).max(1)
        solo=((pad[:,1].amin(1)>.04)&(pad[:,0].amax(1)<.02)).numpy()
        check=active & solo & (stage>=4)
        nearest[check]=np.minimum(nearest[check],xy[check]/1000)
        hits |= active & (stage>4) & (env.peaks[:,0]>.02)
        peak[active]=np.maximum(peak[active],env.peaks[active])
        best[active]=stage[active]
        states.append(env.states.copy())
        ctrl.append(env.cmd.numpy().copy())
        actions.append(a.numpy().copy())
        observations.append(obs.numpy().copy())
        trace.append(np.column_stack((stage,pad.flatten(1).numpy(),mnt.numpy(),xy,v[:,:,2].max(1),
                                      solo,rew.numpy())))
        finished=(done|cut).numpy()
        end[active&finished]=k
        if end.all():break
        if finished.any():env.restart(torch.from_numpy(np.flatnonzero(finished)),1.)
    # Choose the closest example at the highest attained milestone.
    j=int(np.lexsort((nearest,hits.astype(int),-best))[0])
    steps=end[j]
    assert steps
    a=np.stack(actions)[:steps,j]
    o=np.stack(observations)[:steps,j]
    reproduced=float((predict(actor,torch.from_numpy(o))-torch.from_numpy(a)).abs().max())
    assert reproduced<5.e-5
    tr=np.stack(trace)[:steps,j]
    st=np.stack(states)[:steps,j]
    hand=np.flatnonzero(tr[:,0]>=4)
    np.savez_compressed(out/'audit.npz',initial=start[j],states=st,control=np.stack(ctrl)[:steps,j],
                        stages=tr[:,0],actions=a,obs=o,slot=slot[j],speed=speed[j],
                        hand=int(hand[0]+1) if len(hand) else 0)
    with np.load(out/'audit.npz') as record:
        audit=replay(record)
    (out/'contacts.json').write_text(json.dumps(audit,indent=2))
    verified=bool(best[j]==7 and audit['max_state_error']<1.e-6 and audit['stage_mismatches']==0
        and audit['arm_to_arm_contacts']==0 and audit['left_recontacts']==0 and audit['final']['seated'])
    frames=[dict(t=round((t+1)*.018,4),q=[s[1:27].tolist()],p=[s[28:31].tolist()],r=[s[31:35].tolist()],
                 stage=int(m[0]),forces=m[1:5].tolist(),socket_force=m[5],xy_mm=m[6],z_mm=m[7],
                 right_only=bool(m[8]),reward=m[9]) for t,(s,m) in enumerate(zip(st,tr))]
    sample=dict(frames=frames,names=list(env.names),seed=seed,example=j,speed=float(speed[j]),
                slot=slot[j].tolist(),iteration=meta['updates'],verified=verified,engine='mujoco',
                label='LeRobot SAC · '+('自主完成' if verified else '未完成'))
    (out/'sample.json').write_text(json.dumps(sample,ensure_ascii=False))
    info=dict(weights=str(weights),seed=seed,updates=meta['updates'],count=n,
              reached=[int((best>=i).sum()) for i in range(1,8)],example=j,verified=verified,
              actor_max_error=reproduced,peak_median_N=np.median(peak,axis=0).round(3).tolist(),
              peak_max_N=peak.max(0).round(3).tolist(),
              nearest_mm=round(1000*float(nearest.min()),2) if hand.size else None)
    (out/'summary.json').write_text(json.dumps(info))
    print(info,flush=True)
    return info

def watch(a):
    a.out.mkdir(exist_ok=True,parents=True)
    while not (a.run/'STOP').exists() and not (a.out/'STOP').exists():
        for weights in sorted(a.run.glob('actor_*.pt')):
            folder=a.out/weights.stem
            if (folder/'summary.json').exists():continue
            info=test(weights,folder,a.count,a.seed,a.threads)
            with (a.out/'results.jsonl').open('a') as f: f.write(json.dumps(info)+'\n')
            if info['verified']:
                video=Path(__file__).resolve().with_name('show_assembly.py')
                child=dict(os.environ,MUJOCO_GL='egl',
                           COARM7_VIDEO=str(folder.resolve()))
                subprocess.run([sys.executable,str(video),str(folder/'sample.json'),'verified',
                                '--fps','55.555556'],env=child,check=True)
        if (a.run/'finished.json').exists():break
        time.sleep(10)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--run',type=Path,default=Path('var/mjline/hil01'))
    p.add_argument('--weights',type=Path)
    p.add_argument('--count',type=int,default=32)
    p.add_argument('--seed',type=int,default=163725)
    p.add_argument('--threads',type=int,default=5)
    args=p.parse_args()
    if args.weights:test(args.weights,args.out,args.count,args.seed,args.threads)
    else:watch(args)
