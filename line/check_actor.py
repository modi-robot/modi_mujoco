"""Verify every deterministic motor action and applied position target in a clip."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from train import make_policy, load_policy, LineTask
from motor import needs_filter, smooth_commands


@torch.no_grad()
def check(folder, weights):
    net = make_policy(SimpleNamespace(seed=0,device='cpu'))
    meta = load_policy(net, weights)
    net.eval()
    data = np.load(folder/'audit.npz',allow_pickle=False)
    steps = torch.from_numpy(data['decisions'])
    obs,raw,motor = steps.split((88,16,16),dim=1)
    predicted = net.act(obs,deterministic=True)[0]
    previous = torch.cat((torch.zeros_like(motor[:1]),motor[:-1]))
    filtered = smooth_commands(raw,previous) if needs_filter(meta) else raw
    # Actuator clipping is identical in every state, independent of task progress.
    env = LineTask(1,'cpu',0,1)
    full = torch.from_numpy(np.vstack((data['initial'],data['states'][:-1]))).float()
    q = full[:,1:27][:,env.read]
    ctrl = torch.from_numpy(data['control']).float()
    start = torch.cat((q[:1],ctrl[:-1]))
    calculated = (start+motor.clamp(-1.,1.)*env.rate*env.period).clamp(q-.095,q+.095).clamp(env.lo,env.hi)
    joint_obs = (q-env.lo)*2/(env.hi-env.lo)-1
    err = lambda x: float(x.abs().max())
    diffs = dict(raw_action=err(predicted-raw), filter=err(filtered-motor),
                 actuator_target=err(calculated-ctrl), joints=err(obs[:,:16]-joint_obs),
                 previous_action=err(obs[:,48:64]-previous),lag=err(obs[:,32:48]-(start-q)/.1))
    result = dict(iteration=meta['iteration'],decisions=len(steps),motors=16,motor_filter=needs_filter(meta),
                  max_errors=diffs,passed=max(diffs.values())<.00005)
    (folder/'actor_check.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)
    if not result['passed']:
        raise RuntimeError('Inconsistent action provenance')
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('weights',type=Path)
    args=p.parse_args()
    check(args.folder,args.weights)
