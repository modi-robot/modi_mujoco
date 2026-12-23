"""LeRobot Gaussian policy and deterministic, expert-free deployment."""
from pathlib import Path
import hashlib
import numpy as np
import torch
from lerobot.configs import PolicyFeature, FeatureType
from lerobot.policies import GaussianActorPolicy, GaussianActorConfig
from lerobot.utils.constants import ACTION, OBS_STATE


def policy(nx, nu, device='cpu'):
    cfg=GaussianActorConfig(device=device,shared_encoder=False,latent_dim=128,
        input_features={OBS_STATE:PolicyFeature(FeatureType.STATE,(nx,))},
        output_features={ACTION:PolicyFeature(FeatureType.ACTION,(nu,))})
    cfg.policy_kwargs.std_min=.015
    cfg.policy_kwargs.std_max=.075
    cfg.actor_network_kwargs.hidden_dims=[192,128]
    return GaussianActorPolicy(cfg).to(device)


def mean(net,x):
    a=net.actor
    return a.mean_layer(a.network(a.encoder({OBS_STATE:x}))).tanh()


def checksum(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(net,path,meta):
    tmp=path.with_suffix('.tmp')
    torch.save(dict(actor=net.actor.state_dict(),**meta),tmp)
    tmp.replace(path)


class Player:
    def __init__(self,path):
        ck=torch.load(path,map_location='cpu',weights_only=True)
        self.center=ck['center'].numpy()
        self.scale=ck['scale'].numpy()
        self.net=policy(len(self.center),ck['dim']).eval()
        self.net.actor.load_state_dict(ck.pop('actor'))
        self.meta=ck

    @torch.inference_mode()
    def __call__(self,obs):
        x=np.clip((np.asarray(obs,dtype=np.float32)-self.center)/self.scale,-5.,5.)
        return mean(self.net,torch.from_numpy(x[None]))[0].numpy().copy()
