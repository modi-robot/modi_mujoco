"""MuJoCo full-belt CEM optimization and held-out rollouts, with live telemetry."""
import argparse
from pathlib import Path
import time
import json
import numpy as np
import torch
from assembly import Assembly, project, DEFAULT
from train import make_policy, load_policy, LineTask, runtime_options
from broadcast import emit

LOW = np.array([.024,.80,.025,.008,.00026,.667,18.])
HIGH = np.array([.046,.99,.049,.023,.00085,.696,33.])
STD = np.array([.006,.05,.006,.004,.00019,.006,5.])
LIVE = Path('var/mjline/assembly_live')

class TestBed(LineTask):
    """Continue physics after terminal success to test removal of the hand."""
    def score(self,cost):
        won=self.stage==7
        self.stage[won]=6
        old=self.returns[won].clone()
        reward,term,cut,stats=super().score(cost)
        self.stage[won]=7
        self.returns[won]=old
        reward[won]=0
        term[won]=False
        cut[won]=False
        return reward,term,cut,stats

def save(path,record):
    tmp=path.with_suffix('.part')
    tmp.write_text(json.dumps(record,allow_nan=False,ensure_ascii=False)+'\n')
    tmp.replace(path)

def trials(env,net,params,iteration,batch,training=False,live=False):
    n=env.n
    env.record_peaks=True
    env.restart(env.row,1.)
    # Common random starts make candidates comparable, never a mid-trajectory reset.
    if training:
        for k in range(batch,n,batch):
            for x in [env.slot,env.belt_v,env.controls,env.states]:
                x[k:k+batch]=x[:batch]
        env.refresh()
    slot=env.slot.numpy().copy()
    speed=env.belt_v[:,0].numpy().copy()
    start=env.states.copy()
    s=Assembly(env.model,n,params)
    reached=np.zeros((n,8),int)
    end=np.zeros(n,int)
    peak=np.zeros((n,3))
    returns=np.zeros(n)
    shake=np.zeros(n)
    violation=np.zeros(n,bool)
    trace=[]; commands=[]; states=[]
    lock=LIVE/'train.lock'
    begin=time.monotonic()
    line=0
    for t in range(1,821):
        obs=env.observe()
        raw=net.act(obs,deterministic=True)[0]
        act=s.control(obs,raw,project(env))
        jerk=(act-env.prev).numpy()[:,s.arm]
        rew,done,cut,_=env.step(act)
        active=end==0
        stage=env.stage.numpy()
        changed=active & (reached[np.arange(n),stage]==0)
        reached[changed,stage[changed]]=t
        pad,mnt,belt=env.contact_forces()
        pad,mnt=pad.numpy(),mnt.numpy()
        v=(env.ends()-env.slot[:,None]-env.inserts).numpy()
        xy=np.linalg.norm(v[:,:,:2],axis=2).max(1)
        high=v[:,:,2].max(1)
        only=(pad[:,0].max(1)<.02)&(pad[:,1].min(1)>.04)&(mnt<.03)&(belt.numpy()<.03)
        violation|=active & (((stage>=4)&(pad[:,0].max(1)>.02))|
            ((stage==7)&((pad.max((1,2))>.02)|(xy>=.0048)|(np.abs(v[:,:,2]).max(1)>.0015)|(mnt<.08))))
        peak[active]=np.maximum(peak[active],env.peaks[active])
        returns[active]+=rew.numpy()[active]
        shake[active]+=(jerk[active]**2).sum(1)
        if not training:
            trace.append(np.column_stack((stage,pad.reshape(n,4),only,mnt,xy*1000,high*1000,rew.numpy(),s.ph)))
            states.append(env.states.copy())
            commands.append(env.cmd.numpy().copy())
        if live:
            if not active[line]:
                line=np.flatnonzero(active)[0]
            lock.touch()
            emit(LIVE,env,line,t,rew,'装配 CEM · 试验 '+str(line+1),iteration,'train')
            time.sleep(max(0.,begin+t*.018-time.monotonic()))
        passed=reached[:,7]>0
        stop=((done|cut).numpy()&~passed)|(passed&(t>=reached[:,7]+70))|(t==820)
        end[active&stop]=t
        if end.all(): break
    ok=(reached[:,7]>0)&(end-reached[:,7]>=70)&~violation
    # Reward terminal retention, lower shock, smaller command variations and efficiency.
    scores=returns+ok*8.-.37*peak[:,2]-.024*peak[:,1]-.018*peak[:,0]-.12*shake-.003*end-violation*10.
    stats=dict(iteration=iteration,count=n,success=int(ok.sum()),aligned=int((reached[:,5]>0).sum()),
               seated=int((reached[:,6]>0).sum()),mean_reward=float(scores.mean()),
               peak_left=float(peak[:,0].max()),peak_right=float(peak[:,1].max()),
               peak_socket=float(peak[:,2].max()),reached=(reached[:,1:]>0).sum(0).tolist(),
               penalty_violations=int(violation.sum()),elapsed=round(time.monotonic()-begin,2))
    if training:
        return scores.reshape(-1,batch).mean(axis=1),stats
    return stats,locals()

def record(args,stats,data,meta):
    get=lambda name:data[name]
    ok=get('ok')
    eligible=np.where(ok)[0]
    if len(eligible):
        # Select a representative successful episode by rank of sampled peak pad load.
        rank=np.argsort(get('peak')[eligible,:2].max(1))
        j=int(eligible[rank[len(rank)//2]])
    else:
        j=int(np.argmax(get('scores')))
    size=get('end')[j]
    tr=np.stack(get('trace'))[:size,j]
    states=np.stack(get('states'))[:size,j]
    commands=np.stack(get('commands'))[:size,j]
    frames=[]
    for k,(row,x) in enumerate(zip(tr,states)):
        frames.append(dict(t=round((k+1)*.018,4),q=[x[1:27].tolist()],p=[x[28:31].tolist()],
                      r=[x[31:35].tolist()],stage=int(row[0]),forces=row[1:5].tolist(),
                      right_only=bool(row[5]),socket_force=row[6],xy_mm=row[7],z_mm=row[8],
                      reward=row[9],controller=int(row[10])))
    slot=get('slot')[j]
    speed=float(get('speed')[j])
    env=get('env')
    sample=dict(engine='mujoco',names=list(env.names),label='PPO + 腕部视觉伺服 · CEM',
                verified=bool(ok[j]),iteration=stats['iteration'],seed=args.seed,example=j,
                weights=str(args.weights),ppo_iteration=meta['iteration'],speed=speed,
                slot=slot.tolist(),frames=frames)
    np.savez_compressed(args.out/'audit.npz',initial=get('start')[j],states=states,control=commands,
                        slot=slot,speed=speed,hand=get('reached')[j,4],stages=tr[:,0])
    stats.update(seed=args.seed,example=j,example_steps=get('reached')[j].tolist(),
                 successful_ids=eligible.tolist(),parameters=get('s').params[j].tolist(),
                 sampled_pad_median=np.median(get('peak'),axis=0).tolist(),
                 ppo_iteration=meta['iteration'],weights=str(args.weights))
    save(args.out/'sample.json',sample)
    save(args.out/'summary.json',stats)
    print(stats)

@torch.no_grad()
def run(args):
    args.out.mkdir(exist_ok=True,parents=True)
    net=make_policy(args)
    meta=load_policy(net,args.weights)
    net.eval()
    model=json.loads(args.config.read_text()) if args.config else dict(parameters=DEFAULT,iteration=0)
    mean=np.array(model['parameters'])
    offset=model['iteration']
    env=TestBed(args.count,args.device,0,args.threads)
    if not args.rounds:
        stats,data=trials(env,net,mean,offset,1)
        record(args,stats,data,meta)
        return
    batch=args.repeats
    assert args.count%batch==0 and args.count//batch>=6
    rng=np.random.default_rng(args.seed)
    std=STD.copy()
    for it in range(offset+1,offset+1+args.rounds):
        candidates=np.clip(mean+std*rng.normal(size=(args.count//batch,len(mean))),LOW,HIGH)
        candidates[0]=mean
        scores,stats=trials(env,net,np.repeat(candidates,batch,axis=0),it,batch,True,args.live)
        elite=candidates[np.argsort(-scores)[:max(3,len(scores)//4)]]
        mean=.32*mean+.68*elite.mean(0)
        std=np.maximum(.16*STD,.4*std+.60*elite.std(0))
        result=dict(iteration=it,parameters=mean.tolist(),std=std.tolist(),seed=args.seed,
                    ppo_iteration=meta['iteration'],weights=str(args.weights))
        stats.update(parameters=mean.tolist(),best=float(scores.max()))
        print(stats)
        with (args.out/'metrics.jsonl').open('a') as f:
            f.write(json.dumps(stats)+'\n')
        save(args.out/f'control_{it:03}.json',result)
        save(args.out/'model.json',result)
        if args.live:
            with (LIVE/'metrics.jsonl').open('a') as f:
                f.write(json.dumps(stats)+'\n')
            save(LIVE/'model.json',result)
    if args.live:
        (LIVE/'train.lock').unlink(missing_ok=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    runtime_options(parser,32,51621)
    parser.add_argument('--weights',type=Path,default=Path('var/mjline/bridge02/iter_01000.pt'))
    parser.add_argument('--config',type=Path)
    parser.add_argument('--rounds',type=int,default=0)
    parser.add_argument('--repeats',type=int,default=3)
    parser.add_argument('--live',action='store_true')
    run(parser.parse_args())
