"""Run an unmodified 16-output policy on fresh moving-belt starts at real speed."""
import json
from pathlib import Path
from types import SimpleNamespace
import time
import torch
if __package__:
    from .motor import needs_filter, smooth_commands
else:
    from motor import needs_filter, smooth_commands
from train import make_policy,load_policy,LineTask

ROOT=Path('var/mjline')
LIVE=ROOT/'pure02_live'

def publish(env,j,t,reward,iteration,label,mode):
    q,p,r=env.frame()
    pad,mount,_=env.contact_forces()
    frame=dict(t=round(t*env.period,4),q=q[j].tolist(),p=p[j].tolist(),r=r[j].tolist(),
               stage=int(env.stage[j]),slot=env.slot[j].tolist(),speed=float(env.belt_v[j,0]),
               reward=float(reward[j]),forces=pad[j].flatten().tolist(),socket_force=float(mount[j]),
               mode=mode,label=label,iteration=iteration)
    temp=LIVE/(mode+'.part')
    temp.write_text(json.dumps(frame,allow_nan=False))
    temp.replace(LIVE/'frame.json')

def training():
    try:
        return time.time()-(LIVE/'train.lock').stat().st_mtime<3.
    except FileNotFoundError:
        return False

@torch.no_grad()
def stream():
    LIVE.mkdir(parents=True,exist_ok=True)
    net=make_policy(SimpleNamespace(device='cpu',seed=159272))
    env=LineTask(1,'cpu',0,1)
    while True:
        if training():
            time.sleep(.4)
            continue
        base=ROOT/'bridge02'
        if (ROOT/'pure02/latest.pt').exists():
            base=ROOT/'pure02'
        meta=load_policy(net,base/'latest.pt')
        net.eval()
        env.restart(env.row,1.)
        start=time.monotonic()
        for t in range(1,821):
            action=net.act(env.observe(),deterministic=True)[0]
            if needs_filter(meta):
                action = smooth_commands(action, env.prev)
            rew,term,trunc,_=env.step(action)
            if training():
                break
            publish(env,0,t,rew,meta['iteration'],'纯 PPO · '+base.name,'eval')
            time.sleep(max(0.,start+t*env.period-time.monotonic()))
            if bool(term|trunc):
                with (LIVE/'eval.jsonl').open('a') as f:
                    f.write(json.dumps(dict(iteration=meta['iteration'],model=base.name,
                        stage=int(env.stage[0]),steps=t,reward=float(env.returns[0])))+'\n')
                time.sleep(.48)
                break

if __name__=='__main__':
    stream()
