"""LeRobot 0.7.1 SAC + expert and operator demonstrations. No scripted policy."""
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

from lerobot.configs import PolicyFeature, FeatureType
from lerobot.policies import GaussianActorPolicy, GaussianActorConfig
from lerobot.rl.algorithms.sac.configuration_sac import SACAlgorithmConfig
from lerobot.rl.algorithms.sac.sac_algorithm import SACAlgorithm
from lerobot.rl.buffer import ReplayBuffer
from lerobot.rl.data_sources.data_mixer import OnlineOfflineMixer
from lerobot.utils.constants import ACTION, OBS_STATE

def make_actor(device):
    config=GaussianActorConfig(device=device,shared_encoder=False,
        input_features={OBS_STATE: PolicyFeature(type=FeatureType.STATE,shape=(88,))},
        output_features={ACTION: PolicyFeature(type=FeatureType.ACTION,shape=(16,))})
    config.policy_kwargs.std_max=.10
    config.policy_kwargs.std_min=.012
    config.actor_network_kwargs.hidden_dims=[384,256]
    policy=GaussianActorPolicy(config).to(device)
    return policy

def predict(policy,obs):
    a=policy.actor
    z=a.encoder({OBS_STATE:obs})
    return a.mean_layer(a.network(z)).tanh()

class DemoSAC(SACAlgorithm):
    """Vanilla twin-Q and entropy updates with a supervised demo regularizer."""
    def __init__(self,device):
        policy=make_actor(device)
        config=SACAlgorithmConfig.from_policy_config(policy.config)
        config.actor_lr=.000004
        config.critic_lr=.00025
        config.temperature_lr=.00006
        config.discount=.995
        config.temperature_init=.001
        config.target_entropy=-29.
        super().__init__(policy,config)
        self.make_optimizers_and_scheduler()
        self.manual=None
        self.prior=None
        self.last_bc=0.

    def _compute_loss_actor(self,batch):
        loss=super()._compute_loss_actor(batch)
        n=len(batch['action'])//2
        demo=predict(self.policy,batch['state'][OBS_STATE][n:])
        clone=F.mse_loss(demo,batch['action'][n:])
        self.last_bc=clone.detach().item()
        # Manual corrections already enter both buffers. Oversample their
        # supervised loss while they are still rare among the 20 demos.
        if self.prior is not None:
            x=batch['state'][OBS_STATE]
            with torch.no_grad():
                target=predict(self.prior,x)
            delta=predict(self.policy,x)-target
            clone=clone+.65*delta.square().mean()+.45*delta[:,[7,15]].square().mean()
        if self.manual is not None and len(self.manual):
            h=self.manual.sample(32)
            human=predict(self.policy,h['state'][OBS_STATE])
            clone=clone+.20*F.mse_loss(human,h['action'])
        return loss+420.*clone

def memory(capacity,device):
    return ReplayBuffer(capacity=capacity,device=device,storage_device='cpu',
                        state_keys=[OBS_STATE],optimize_memory=False,use_drq=False)

def add(buffer,x,u,r,y,done,cut=False):
    buffer.add(state={OBS_STATE:x},action=u,reward=float(r),next_state={OBS_STATE:y},
               done=bool(done),truncated=bool(cut))

def demonstrations(path):
    paths=sorted(path.glob('episode_*.npz'))
    if len(paths)!=20: raise ValueError('Expected 20 complete new recordings')
    data=[]
    for f in paths:
        with np.load(f,allow_pickle=False) as d:
            assert d['stage'][-1]==7 and d['done'][-1] and d['done'].sum()==1
            assert np.allclose(d['next_obs'][:,48:64],d['action'])
            data.append([d[k] for k in ['obs','action','reward','next_obs','done']])
    return [torch.as_tensor(np.concatenate(col),dtype=torch.float32) for col in zip(*data)]

def save_actor(path,policy,updates,**kwargs):
    tmp=path.with_suffix('.part')
    torch.save(dict(actor=policy.actor.state_dict(),updates=updates,**kwargs),tmp)
    tmp.replace(path)

def load_actor(path,policy):
    ck=torch.load(path,map_location='cpu',weights_only=True)
    policy.actor.load_state_dict(ck.pop('actor'))
    return ck

def warmup(alg,x,u,out,steps,device):
    opt=torch.optim.Adam(alg.policy.get_optim_params()['actor'],lr=.0008)
    x,u=x.to(device),u.to(device)
    for i in range(1,steps+1):
        if i in (steps//2,steps*4//5):
            for group in opt.param_groups: group['lr']*=.28
        ids=torch.randint(len(x),(256,),device=device)
        obs=x[ids].clone()
        obs[:,:48]+=.0015*torch.randn_like(obs[:,:48])
        obs[:,48:64]+=.018*torch.randn_like(obs[:,48:64])
        err=predict(alg.policy,obs)-u[ids]
        loss=err.square().mean()+.12*err[:,[7,15]].square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if i%250==0 or i==steps:
            print('BC',i,'loss',float(loss.detach()),flush=True)
    save_actor(out/'bc.pt',alg.policy,0,bc_steps=steps)
