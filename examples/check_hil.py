"""离线检查 LeRobot 接口、三个关节级场景、回放混合与一次 SAC 更新。"""
from importlib import import_module
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / folder) for folder in ('joint_hil', 'showcase', 'line')]
os.environ.update(HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1')

import numpy as np
import torch
from lerobot.datasets import LeRobotDataset
from lerobot.rl.data_sources.data_mixer import OnlineOfflineMixer
from hil_sac import add, memory
import joint
from learner import JointSAC


def step_batch(task, model, seed):
    env = import_module('j_' + task).Task() if model is None else joint.environment(task)
    buffer = memory(64, 'cpu')
    x = env.reset(seed)
    for _ in range(32):
        obs = torch.as_tensor(x, dtype=torch.float32)
        if model is None:
            action = torch.as_tensor(env.expert(), dtype=torch.float32)
        else:
            with torch.no_grad():
                action = joint.mean(model, obs[None])[0]
        nxt, reward, done, _ = env.step(action.numpy())
        add(buffer, obs, action, reward, torch.as_tensor(nxt, dtype=torch.float32), done)
        if done:
            seed += 1
            nxt = env.reset(seed)
        x = nxt
    return buffer, len(x), env.dim


def main():
    torch.set_num_threads(1)
    torch.manual_seed(123)
    np.random.seed(123)
    if not callable(LeRobotDataset.create):
        raise RuntimeError('LeRobot 缺少数据集创建接口')
    for name in joint.TASKS:
        # 按顺序先录制小批演示，随后 joint.environment 会禁用对应任务的专家。
        offline, size, dim = step_batch(name, None, 81140)
        model = joint.policy(size, dim, 'cpu')
        online, _, _ = step_batch(name, model, 300001)
        mixer = OnlineOfflineMixer(online, offline, .5)
        algo = JointSAC(model, memory(64, 'cpu'), smooth_drawer=(name == 'drawer'))
        before = [p.detach().clone() for p in model.actor.parameters()]
        info = algo.update(iter(lambda: mixer.sample(32), None))
        losses = [float(info.losses[k]) for k in ('loss_actor', 'loss_critic')]
        changed = any(not torch.equal(a, b) for a, b in zip(before, model.actor.parameters(), strict=True))
        if not changed or not np.isfinite(losses).all():
            raise RuntimeError(f'{name} 的参数或损失无效')
        print(f'PASS {name} observation={size} action={dim} losses={losses} actor_updated={changed}')


if __name__ == '__main__':
    main()
