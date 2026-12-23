"""关节空间策略。在线采集、纠偏和独立评测共享，只有离线录制程序能调用专家。"""
import hashlib
import json
import os
from importlib import import_module
from pathlib import Path
import numpy as np
import torch
from lerobot.configs import PolicyFeature, FeatureType
from lerobot.policies import GaussianActorConfig, GaussianActorPolicy
from lerobot.utils.constants import ACTION, OBS_STATE

TASKS = ('sorter', 'drawer', 'balance')
HERE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sources(name):
    src = HERE.parent / 'showcase'
    paths = [HERE / ('j_' + name + '.py'), src / (name + '.py'), src / 'rig.py',
             HERE.parent / 'assets/robot.xml', HERE / 'joint.py']
    return {p.name: digest(p) for p in paths}


def write(path, obj):
    tmp = path.with_suffix(f'.{os.getpid()}.part')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def log(path, obj):
    with path.open('a') as f:
        print(json.dumps(obj, ensure_ascii=False, allow_nan=False), file=f)


def no_expert(*args, **kwargs):
    raise RuntimeError('Expert code disabled after offline demonstration recording')


def environment(name):
    assert name in TASKS
    task = import_module('j_' + name).Task
    task.expert = no_expert
    import_module(name).Task.expert = no_expert
    return task()


def policy(nx, nu, device):
    cfg = GaussianActorConfig(
        device=device, shared_encoder=False,
        input_features={OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(nx,))},
        output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(nu,))})
    cfg.policy_kwargs.std_min = .012
    cfg.policy_kwargs.std_max = .10
    cfg.actor_network_kwargs.hidden_dims = [384, 256]
    return GaussianActorPolicy(cfg).to(device)


def mean(net, x):
    a = net.actor
    return a.mean_layer(a.network(a.encoder({OBS_STATE: x}))).tanh()


def save(path, data):
    tmp = path.with_suffix('.tmp')
    torch.save(data, tmp)
    tmp.replace(path)


def norm(obs, meta):
    return np.clip((obs - meta['center'].numpy()) / meta['scale'].numpy(), -6., 6.).astype('f')


class Player:
    def __init__(self, path):
        self.net = None
        self.load(path)

    def load(self, path):
        data = torch.load(path, map_location='cpu', weights_only=True)
        params = data.pop('actor')
        if self.net is None:
            assert data['source'] == sources(data['task'])
            self.net = policy(len(data['center']), data['dim'], 'cpu').eval()
        else:
            assert self.meta['source'] == data['source']
        self.net.actor.load_state_dict(params)
        self.meta = data

    @torch.inference_mode()
    def __call__(self, obs):
        x = norm(np.asarray(obs, dtype='f'), self.meta)
        return mean(self.net, torch.from_numpy(x[None]))[0].numpy().copy()
