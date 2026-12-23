"""Single-host LeRobot SAC. Autonomous transitions and intervention packets share one buffer."""
import argparse
from copy import deepcopy
from importlib import import_module
from pathlib import Path
import json
import time
import numpy as np
import torch
from torch.nn import functional as F
from lerobot.rl.algorithms.sac.configuration_sac import SACAlgorithmConfig
from lerobot.rl.algorithms.sac.sac_algorithm import SACAlgorithm
from lerobot.rl.buffer import ReplayBuffer
from lerobot.rl.data_sources.data_mixer import OnlineOfflineMixer
from actor import policy,mean,save,OBS_STATE,ACTION,Player,checksum
from learn import write,demonstrations,validate


class GuidedSAC(SACAlgorithm):
    """Twin Q and entropy updates from LeRobot with demonstration and trust penalties."""
    def __init__(self,net,lr,guidance):
        cfg=SACAlgorithmConfig.from_policy_config(net.config)
        cfg.actor_lr=lr
        cfg.critic_lr=.0003
        cfg.temperature_lr=.0001
        cfg.temperature_init=.003
        cfg.discount=.99
        cfg.target_entropy=-2.*net.config.output_features[ACTION].shape[0]
        super().__init__(net,cfg)
        self.make_optimizers_and_scheduler()
        self.prior=deepcopy(net).eval().requires_grad_(False)
        self.corrections=None
        self.guidance=guidance

    def _compute_loss_actor(self,batch):
        loss=super()._compute_loss_actor(batch)
        x=batch['state'][OBS_STATE]
        pred=mean(self.policy,x)
        half=len(x)//2
        # OnlineOfflineMixer places demonstrations in the second half.
        clone=F.mse_loss(pred[half:],batch[ACTION][half:])
        with torch.no_grad():
            prior=mean(self.prior,x)
        penalty=clone+.32*F.mse_loss(pred,prior)
        if self.corrections is not None and len(self.corrections):
            h=self.corrections.sample(min(len(self.corrections),32))
            penalty+=.28*F.mse_loss(mean(self.policy,h['state'][OBS_STATE]),h[ACTION])
        self.imitation=float(clone.detach())
        return loss+self.guidance*penalty


def run(args):
    out=args.run
    device=args.device
    torch.manual_seed(args.seed)
    rng=np.random.default_rng(args.seed)
    name,data=demonstrations(out.parent)
    task=import_module(name).Task()
    actor=Player(out/'bc.pt')
    meta=actor.meta
    assert meta['environment']==checksum(name+'.py') and meta['rig']==checksum('rig.py')
    if (out/'training.pt').exists() and not args.resume:
        raise FileExistsError('Preserve trained checkpoints or use --resume')
    for folder in ['inbox','human','online']:
        (out/folder).mkdir(exist_ok=True)
    net=policy(len(actor.center),task.dim,device)
    net.actor.load_state_dict(actor.net.actor.state_dict())
    algo=GuidedSAC(net,args.lr,args.guidance)
    def buffer(n):
        return ReplayBuffer(capacity=n,device=device,storage_device='cpu',state_keys=[OBS_STATE],
                            optimize_memory=False,use_drq=False)
    online,offline,manual=buffer(60000),buffer(60000),buffer(10000)
    algo.corrections=manual
    status=dict(task=name,steps=0,updates=0,human_steps=0,episodes=0,successes=0,
                expert_steps=len(data[0]),ratio=.5,device=device,started=time.time())
    def insert(cols,is_demo=False):
        x,a,y,r,d=cols[:5]
        def norm(z):
            return torch.as_tensor(np.clip((z-actor.center)/actor.scale,-5,5),dtype=torch.float32)
        for i,(u,v,b) in enumerate(zip(norm(x),norm(y),torch.as_tensor(a,dtype=torch.float32))):
            record=({OBS_STATE:u},b,float(r.reshape(-1)[i]),{OBS_STATE:v},bool(d.reshape(-1)[i]),False)
            (offline if is_demo else online).add(*record)
            if len(cols)>5 and cols[5][i]:
                manual.add(*record)
                offline.add(*record)
                status['human_steps']+=1
    insert(data,True)
    def ingest(path):
        with np.load(path,allow_pickle=False) as z:
            insert([z[k] for k in ('obs','action','next_obs','reward','done','human')])
    if args.resume:
        ck=torch.load(out/'training.pt',map_location=device,weights_only=True)
        net.actor.load_state_dict(ck['actor'])
        algo.load_state_dict(ck['algorithm'],device=device)
        for key,opt in algo.optimizers.items():
            opt.load_state_dict(ck['optimizers'][key])
        status=ck['status']
        status['human_steps']=0
        for path in sorted((out/'online').glob('*.npz'))+sorted((out/'human').glob('*.npz')):
            ingest(path)
        algo._optimization_step=status['updates']
        rng.bit_generator.state=ck['rng']
        torch.set_rng_state(ck['cpu_rng'].cpu())
        torch.cuda.set_rng_state(ck['cuda_rng'].cpu(),device)
    mixer=OnlineOfflineMixer(online,offline,.5)
    batches=iter(lambda:mixer.sample(192),None)
    def publish():
        meta.update(updates=status['updates'],human_steps=status['human_steps'],steps=status['steps'])
        save(net,out/'latest.pt',meta)
        write(out/'status.json',status)
    def checkpoint():
        tmp=out/'training.tmp'
        torch.save(dict(algorithm=algo.state_dict(),actor=net.actor.state_dict(),
                        optimizers={k:v.state_dict() for k,v in algo.optimizers.items()},
                        status=status,rng=rng.bit_generator.state,cpu_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state(device)),tmp)
        tmp.replace(out/'training.pt')
    def receive():
        frames=status['human_steps']
        for file in sorted((out/'inbox').glob('*.npz')):
            ingest(file)
            file.replace(out/'human'/file.name)
        return status['human_steps']-frames
    def update(count):
        for _ in range(count):
            st=algo.update(batches)
            status['updates']+=1
        status.update(critic=float(st.losses['loss_critic']),imitation=algo.imitation,
                      alpha=float(algo.temperature),stamp=time.time())
        publish()
    def assess():
        target=out/f"actor_{status['updates']:06d}.pt"
        save(net,target,meta)
        result=validate(task,target,8)
        write(target.with_suffix('.json'),result)
        checkpoint()
    publish()
    prior_block=status['updates']//args.interval
    while status['updates']<args.steps and not (out/'STOP').exists():
        receive()
        actor.net.actor.load_state_dict(net.actor.state_dict())
        seed=int(rng.integers(120000,800000))
        x=task.reset(seed)
        rec=[]
        for k in range(task.horizon):
            pred=actor(x)
            action=np.clip(pred+rng.normal(size=task.dim)*args.explore,-1,1).astype('f')
            y,r,done,info=task.step(action)
            rec.append((x.copy(),action,y.copy(),float(r),bool(done),False,pred))
            x=y
            if done:break
        arrays={key:np.asarray(col) for key,col in zip(('obs','action','next_obs','reward','done',
                'human','proposal'),zip(*rec),strict=True)}
        ep=status['episodes']+1
        np.savez_compressed(out/'online'/f'{ep:05d}.npz',**arrays,seed=seed,updates=status['updates'])
        insert(list(arrays.values())[:6])
        status.update(episodes=ep,successes=status['successes']+int(info['success']),
                      steps=status['steps']+len(rec),reward=float(arrays['reward'].sum()))
        if len(online)>=96:
            update(min(max(len(rec)//2,1),args.steps-status['updates']))
        row={**status,'seed':seed,'last_stage':int(info['stage']),'success':bool(info['success'])}
        with (out/'learning.jsonl').open('a') as f:
            f.write(json.dumps(row)+'\n')
        if ep%5==0: print(row,flush=True)
        if status['updates']//args.interval>prior_block or status['updates']==args.steps:
            prior_block=status['updates']//args.interval
            assess()
    checkpoint()
    write(out/'completed.json',status)
    print('FINISHED',status,flush=True)
    # Only user intervention can cause new updates past the requested budget.
    while args.listen and not (out/'STOP').exists():
        num=receive()
        if num and len(online)>=96:
            update(max(8,min(64,num)))
            checkpoint()
            print('INTERVENTION',num,status,flush=True)
        time.sleep(.5)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('run',type=Path)
    p.add_argument('--steps',type=int,default=2100)
    p.add_argument('--interval',type=int,default=700)
    p.add_argument('--seed',type=int,default=7911)
    p.add_argument('--lr',type=float,default=1.2e-5)
    p.add_argument('--guidance',type=float,default=160)
    p.add_argument('--explore',type=float,default=.026)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--listen',action='store_true')
    run(p.parse_args())
