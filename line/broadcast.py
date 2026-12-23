"""Real-time MuJoCo evaluation, independent of the trainer."""
import time
import json
from pathlib import Path
from types import SimpleNamespace
import torch
from train import make_policy, load_policy, LineTask
from wrist_servo import WristServo

def emit(folder, env, j, t, reward, label, iteration, mode):
    q, p, r = env.frame()
    pad, mount, _ = env.contact_forces()
    rec = dict(t=round(t*env.period, 4), q=q[j].tolist(), p=p[j].tolist(), r=r[j].tolist(),
               stage=int(env.stage[j]), slot=env.slot[j].tolist(), speed=float(env.belt_v[j,0]),
               reward=float(reward[j]), forces=pad[j].flatten().tolist(), socket_force=float(mount[j]),
               mode=mode, label=label, iteration=iteration)
    temp = folder / (mode+'.tmp')
    temp.write_text(json.dumps(rec, allow_nan=False))
    temp.replace(folder / 'frame.json')

@torch.no_grad()
def stream():
    from fit_assembly import TestBed
    root = Path('var/mjline')
    folder = root / 'assembly_live'
    folder.mkdir(exist_ok=True, parents=True)
    net = make_policy(SimpleNamespace(device='cpu', seed=321))
    env = TestBed(1,'cpu',0,1)
    env.record_peaks = True
    run = 0
    def training():
        try:
            return time.time()-(folder/'train.lock').stat().st_mtime < 4
        except FileNotFoundError:
            return False
    while True:
        if training():
            time.sleep(.3)
            continue
        run += 1
        ready = (folder/'model.json').exists()
        latest = run%4==0 and not ready
        w = 'latest.pt' if latest else 'iter_01000.pt'
        meta = load_policy(net,root/'bridge02'/w)
        net.eval()
        env.restart(env.row,1.)
        label = 'PPO 最新权重' if latest else 'PPO + 腕部交接'
        iteration = meta['iteration']
        if ready:
            from assembly import Assembly, project
            config = json.loads((folder/'model.json').read_text())
            servo = Assembly(env.model,1,config['parameters'])
            iteration = config['iteration']
            label = 'PPO + 装配闭环'
        else:
            servo = WristServo(env.model,1)
        start = time.monotonic()
        finished = 0
        violation = False
        peaks = [0.,0.,0.]
        for t in range(1,821):
            obs = env.observe()
            raw = net.act(obs,deterministic=True)[0]
            action = raw if latest else (servo.control(obs,raw,project(env)) if ready else servo.act(obs,raw))
            reward,done,cut,_ = env.step(action)
            if training():
                break
            peaks = [max(a,b) for a,b in zip(peaks,env.peaks[0].tolist())]
            if env.stage[0]>=4:
                pad,mount,_=env.contact_forces()
                violation |= bool(pad[0,0].max()>.02)
            if env.stage[0]==7:
                finished = finished or t
                delta = env.ends()[0] - env.slot[0] - env.inserts
                violation |= bool((pad.max()>.02)|(mount[0]<.08)|
                                  (delta[:,:2].norm(dim=1).max()>=.0048)|(delta[:,2].abs().max()>.0015))
            emit(folder,env,0,t,reward,label,iteration,'eval')
            time.sleep(max(0., start+t*.018-time.monotonic()))
            if (not finished and bool(done|cut)) or (not ready and t>=280) or (finished and t>=finished+70):
                if ready:
                    record=dict(time=int(time.time()),iteration=iteration,reached=int(env.stage[0]),
                                success=bool(finished and t>=finished+70 and not violation),peak_N=peaks)
                    with (folder/'eval.jsonl').open('a') as f:
                        f.write(json.dumps(record)+'\n')
                time.sleep(.6)
                break

if __name__=='__main__':
    stream()
