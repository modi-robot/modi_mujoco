"""One PPO actor always controls all sixteen motors. No scripted motion.

The curriculum uses snapshot resets reached by an earlier PPO actor. Observations
and all success tests are inherited from LineTask. Additional feedback affects
rewards only. The forward policy never receives the stage or reward.
"""
from pathlib import Path
import argparse
import os
import json
import math
import time
import torch
from train import LineTask, make_policy, load_policy, runtime_options, summarize, VERSION
from pure_bank import load_bank, restore
from pure_live import LIVE, publish
from motor import smooth_commands, needs_filter


class CarryTask(LineTask):
    def __init__(self, args, training):
        super().__init__(args.count, args.device, 0, args.threads)
        self.bank = load_bank(args.bank)
        self.special = (self.row < training) & (self.row % 5 >= 2)
        self.progress = torch.zeros(self.n)
        self.last_score = torch.zeros(self.n)
        self.impact = torch.zeros(self.n)
        self.filtered = args.filtered
        self.best_xy = torch.ones(self.n)
        self.clean = torch.ones(self.n, dtype=torch.bool)
        self.record_peaks = True
        self.arm = [*range(7), *range(8, 15)]

    def restart(self, ids, level):
        ids = ids.cpu()
        full, partial = ids[~self.special[ids]], ids[self.special[ids]]
        super().restart(full, 1.)
        if len(partial):
            rows = torch.randint(len(self.bank['age']), (len(partial),)).numpy()
            restore(self, partial, self.bank, rows)
            self.mode[partial] = 3
            self.returns[partial] = 0.
        self.progress[ids] = -1.e3
        self.last_score[ids] = -1.e3
        self.impact[ids] = 0.
        self.best_xy[ids] = 1.
        self.clean[ids] = True

    def step(self, action):
        raw = smooth_commands(action, self.prev) if self.filtered else action.cpu()
        self.rough = (raw[:, self.arm] - self.prev[:, self.arm]).square().mean(1)
        pushed = self.cmd + raw*self.rate*self.period
        self.limit = ((pushed-pushed.clamp(self.lo,self.hi))[:,self.arm].abs()/.01044).mean(1)
        return super().step(raw)

    def score(self, cost):
        prev = self.stage
        reward, done, cut, stat = super().score(cost)
        pad, mount, belt = self.contact_forces()
        gap = (self.targets-self.palms_xyz).norm(dim=2)
        held = (pad.amin(-1)>.04)&(gap<.023)
        clear = (pad[:,0].amax(-1)<.02)&(self.q[:,7]<.535)
        left, right = held.unbind(1)
        delta = self.ends() - self.slot[:,None] - self.inserts
        xy = delta[:,:,:2].norm(dim=2).amax(1)
        high,low = delta[:,:,2].amax(1),delta[:,:,2].amin(1)
        tilt = high-low
        passing, opening = prev==2, prev==3
        moving = (prev==4)|(prev==5)
        distance = gap[:,1]
        transfer = -17.*distance.clamp_max(.5)+1.8*torch.exp(-distance/.042)
        possession = 1.7*((.75-self.cmd[:,7])/.23).clamp(0,1)+.65*clear
        # Pay only new best progress under load. No joint references or waypoints.
        transport = (-62*xy - 21*tilt - 8*high.abs() - 16*(-low).relu()
                     + 3*torch.exp(-xy/.032) + 2*torch.exp(-xy/.006))
        insert = -130*high.abs() - 90*tilt - 160*xy
        value = torch.where(passing,transfer,torch.where(opening,possession,
                             torch.where(prev==4,transport,insert)))
        eligible = (passing&left)|(opening&right)|(moving&right&clear)
        first = self.progress < -999.
        gain = (value-self.progress).clamp(0,1.)*eligible*(~first)
        change = (value-self.last_score).clamp(-1.,1.)*eligible*(self.last_score > -999.)
        self.last_score = torch.where(eligible, value, self.last_score)
        self.last_score[prev!=self.stage] = -1.e3
        self.progress = torch.where(eligible,torch.maximum(value,self.progress),self.progress)
        self.progress[prev!=self.stage] = -1.e3
        self.best_xy = torch.where(moving&right&clear, torch.minimum(xy,self.best_xy),self.best_xy)
        regrasp = moving & (pad[:,0].amax(-1)>.02)
        independent = (prev==4)&right&clear&(mount<.03)&(belt<.03)
        keep = independent & self.clean & (self.timer<=140)
        self.clean &= (~moving)|independent
        peak = torch.from_numpy(self.peaks).float()
        shock = ((peak[:,:2].amax(1)-20.)/55.).clamp(0,2.) + ((peak[:,2]-6.)/12.).clamp(0,2.)
        new_impact = (shock-self.impact).relu()
        self.impact = torch.maximum(self.impact,shock)
        extra = (gain + .75*change*moving + .024*keep + .55*(keep&(self.timer==48))
                 - .018*regrasp - .11*self.rough - .015*self.limit
                 - .012*shock - .75*new_impact
                 - 3.*(moving&done&(~right)) - .007*opening)
        self.returns += extra
        stat[:,3] = self.returns
        return reward+extra,done,cut,stat

def train(args):
    n = args.count - args.count//8
    net = make_policy(args)
    meta = load_policy(net,args.weights)
    args.filtered = needs_filter(meta)
    net.settings.update(gamma=.998,gae_lambda=.98,ent_coef=.00042)
    for group in net.optimizer.param_groups:
        group['lr'] = args.lr
    with torch.no_grad():
        scale=net.log_std.view(2,8)
        scale[:,:7].clamp_(math.log(.15),math.log(.27))
        scale[:,7].clamp_(math.log(.07),math.log(.125))
    env = CarryTask(args,n)
    env.restart(env.row,1.)
    obs = env.observe()
    initial = [x.detach().clone() for x in net.actor.parameters()]
    total = meta['train_steps']
    start = time.monotonic()
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/'pid').write_text(str(os.getpid()))
    cfg=dict(task=VERSION,engine='mujoco',curriculum='ppo-only-carry',checkpoint=str(args.weights),
             training=n,probe=args.count-n,seed=args.seed,threads=args.threads,bank=str(args.bank),
             motor_filter=args.filtered, evaluate=False,
             iterations=args.iterations,horizon=args.horizon,lr=args.lr,device=args.device)
    (args.out/'config.json').write_text(json.dumps(cfg,indent=2))
    if args.live:
        LIVE.mkdir(exist_ok=True,parents=True)
    with (args.out/'metrics.jsonl').open('x',buffering=1) as out:
        for step in range(1,args.iterations+1):
            k=meta['iteration']+step
            events, batch, closest = [], [], []
            for t in range(args.horizon):
                a,lp,v=net.act(obs[:n])
                probe=net.act(obs[n:],deterministic=True)[0]
                action=torch.cat((a,probe))
                r,term,trunc,stat=env.step(action)
                if args.live:
                    (LIVE/'train.lock').touch()
                    publish(env,0,int(env.age[0]),r,k,'纯 PPO · '+args.out.name,'train')
                events.append(stat)
                next_obs=env.observe()
                batch.append((obs[:n],a,lp,v,r[:n],term[:n],trunc[:n],net.value(next_obs[:n])))
                ids=(term|trunc).nonzero().flatten()
                if len(ids):
                    closest.extend(env.best_xy[ids.cpu()].tolist())
                    env.restart(ids,1.)
                    next_obs=env.observe()
                obs=next_obs
            events=torch.stack(events)
            train_stats=summarize(events[:,:n])
            probe_stats=summarize(events[:,n:])['full']
            if probe_stats['success']:
                net.save(args.out/'candidate.pt',dict(**cfg,iteration=k-1,train_steps=total))
            info=net.update(*(torch.stack(seq) for seq in zip(*batch)))
            with torch.no_grad():
                scale=net.log_std.view(2,8)
                scale[:,:7].clamp_(math.log(.085),math.log(.38))
                scale[:,7].clamp_(math.log(.047),math.log(.17))
            total+=n*args.horizon
            delta=sum((x.detach()-p).square().sum() for x,p in zip(net.actor.parameters(),initial)).sqrt()
            valid=[x for x in closest if x<1.]
            rec=dict(iteration=k,train_steps=total,elapsed_s=round(time.monotonic()-start,2),
                     train=train_stats,probe=probe_stats,actor_l2=float(delta),
                     closest_mm=round(min(valid)*1000,2) if valid else None,
                     mean_distance_mm=round(sum(valid)*1000/len(valid),2) if valid else None,**info)
            line=json.dumps(rec,allow_nan=False)
            out.write(line+'\n')
            print(line,flush=True)
            stop=step==args.iterations or (args.out/'STOP').exists()
            if step==1 or k%10==0 or stop:
                extra=dict(**cfg,iteration=k,train_steps=total)
                net.save(args.out/'latest.pt',extra)
                if k%100==0 or stop:
                    net.save(args.out/f'iter_{k:05d}.pt',extra)
            if stop: break
    (args.out/'finished.json').write_text(line)
    if args.live:
        (LIVE/'train.lock').unlink(missing_ok=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    runtime_options(p,128,286153)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--bank',type=Path,required=True)
    p.add_argument('--iterations',type=int,default=1800)
    p.add_argument('--lr',type=float,default=.00011)
    p.add_argument('--horizon',type=int,default=48)
    p.add_argument('--live',action='store_true')
    train(p.parse_args())
