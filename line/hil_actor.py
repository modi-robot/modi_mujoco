"""Persistent LeRobot HIL-SERL actor, local keyboard and independent MuJoCo physics.

Only two sources of commands are permitted: a sampled neural policy, and
operator inputs. Never use an expert controller or a reference trajectory.
"""
import argparse
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from env import LineTask
from hil_sac import make_actor, load_actor, predict
from hil_panel import Panel

KEYS=('obs','action','policy_action','reward','next_obs','done','truncated','human',
      'manual','stage','force_peak','episode','weight')
class Packets:
    def __init__(self,folder):
        self.path=folder/'inbox'
        self.path.mkdir(parents=True,exist_ok=True)
        self.rows=[]
    def add(self,row):
        self.rows.append(row)
        if len(self.rows)>=24 or row[5] or row[6] or row[7] and len(self.rows)>=6:
            self.flush()
    def flush(self,interrupt=False):
        if not self.rows: return
        cols={k:np.asarray(x) for k,x in zip(KEYS,zip(*self.rows))}
        if interrupt: cols['truncated'][-1]=True
        path=self.path/f'{time.time_ns()}_{os.getpid()}.npz'
        tmp=path.with_suffix('.part')
        with tmp.open('wb') as f: np.savez(f,**cols)
        tmp.replace(path)
        self.rows.clear()

@torch.no_grad()
def run(args):
    out=args.out
    torch.manual_seed(args.seed)
    policy=make_actor('cpu').eval()
    env=LineTask(1,'cpu',0,1)
    env.record_peaks=True
    std_limits=env.limits.clone()
    queue=Packets(out)
    panel=Panel(env)
    report=out/'actor.json'
    totals=json.loads(report.read_text()) if report.exists() else dict(steps=0,episodes=0,success=0,
        interventions=0,human_steps=0,assisted_success=0,resets=0)
    was_manual=False
    stats={}
    try:
        while not (out/'STOP').exists():
            meta=load_actor(out/'latest.pt',policy)
            weight=meta['updates']
            env.restart(env.row,1.)
            env.limits.copy_(std_limits)
            peak=np.zeros(3)
            assisted=False
            t=0
            while True:
                begin=time.monotonic()
                manual,correction,reset,quit=panel.input()
                if quit or (out/'STOP').exists(): return
                if reset:
                    queue.flush(True)
                    totals['resets']+=1
                    break
                if manual and not was_manual: totals['interventions']+=1
                if was_manual and not manual:
                    queue.flush()
                    weight=load_actor(out/'latest.pt',policy)['updates']
                was_manual=manual
                assisted |= manual
                obs=env.observe()
                proposal=predict(policy,obs)
                # Small independent exploration noise, no task-dependent offsets.
                proposal=(proposal+torch.randn_like(proposal)*args.explore).clamp(-1,1)
                action=torch.from_numpy(correction.reshape(1,16)).float() if manual else proposal
                # A person may stop to think. Do not count this time against the
                # stage timeout. Physical failure and success still end an episode.
                if manual: env.limits[env.stage[0]]+=1
                human=bool(manual and np.any(np.abs(correction)>1.e-6))
                if human: totals['human_steps']+=1
                previous=env.prev.clone()
                reward,term,cut,_=env.step(action)
                next_obs=env.observe()
                if assisted and env.age[0]>=820:
                    cut[:]=False
                loads=env.peaks[0]
                peak=np.maximum(peak,loads)
                # Smoothness and excessive-load cost never change the action.
                fee=.004*float((action-previous).square().mean())+.0007*max(0.,max(loads[:2])-20.)+.002*max(0.,loads[2]-7.)
                reward-=fee
                env.returns-=fee
                stage=int(env.stage[0])
                totals['steps']+=1
                t+=1
                queue.add((obs[0].numpy(),action[0].numpy(),proposal[0].numpy(),float(reward[0]),
                           next_obs[0].numpy(),bool(term[0]),bool(cut[0]),human,manual,stage,
                           loads.copy(),totals['episodes'],weight))
                done=bool(term[0] or cut[0])
                if done:
                    totals['episodes']+=1
                    if stage==7:
                        totals['assisted_success' if assisted else 'success']+=1
                if t==1 or t%12==0 or done:
                    stats=json.loads((out/'learner.json').read_text())
                    tmp=report.with_suffix('.part')
                    tmp.write_text(json.dumps(totals))
                    tmp.replace(report)
                q,p,r=env.frame()
                pad,fixture,_=env.contact_forces()
                frame=dict(q=q[0].tolist(),p=p[0].tolist(),r=r[0].tolist(),t=t*env.period,
                           slot=env.slot[0].tolist(),speed=float(env.belt_v[0,0]),stage=stage,
                           forces=pad[0].flatten().tolist(),reward=float(reward[0]),socket_force=float(fixture[0]))
                info={**stats,**totals,'policy':weight,'manual':manual,'return':float(env.returns[0])}
                panel.show(frame,info)
                time.sleep(max(0.,begin+env.period-time.monotonic()))
                if done:
                    rec=dict(**totals,stage=stage,episode_steps=t,episode_return=float(env.returns[0]),
                             peak_N=peak.tolist(),assisted=assisted,weight=weight)
                    with (out/'episodes.jsonl').open('a') as f: f.write(json.dumps(rec)+'\n')
                    print(rec,flush=True)
                    break
    finally:
        queue.flush(True)
        panel.close()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seed',type=int,default=668301)
    p.add_argument('--explore',type=float,default=.009)
    run(p.parse_args())
