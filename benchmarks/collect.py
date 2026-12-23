"""Expert demonstrations. Kept out of policy playback and evaluation."""
from pathlib import Path

import gymnasium as gym
import numpy as np

from . import REACH


def collect(task, count, seed, noise, path):
    """Collect consecutive episodes with optional noisy execution and clean labels."""
    env = gym.make(task).unwrapped
    rng = np.random.default_rng(seed + 729)
    observations, labels, actions, terminals, rewards, success = [], [], [], [], [], []
    try:
        for episode in range(count):
            options = {"targets": 3} if task == REACH else None
            x, _ = env.reset(seed=seed + episode, options=options)
            while True:
                label = env.expert_action()
                u = np.clip(label + rng.normal(0., noise, len(label)), -1., 1.).astype(np.float32)
                observations.append(x)
                labels.append(label)
                actions.append(u)
                x, r, term, trunc, info = env.step(u)
                rewards.append(r)
                terminals.append(term or trunc)
                if term or trunc:
                    success.append(info["is_success"])
                    break
    finally:
        env.close()
    data = dict(task=task, obs=observations, label=labels, action=actions, reward=rewards,
                end=terminals, success=success, seed=seed, noise=noise)
    np.savez_compressed(Path(path), **data)
    print(f"sim_expert {sum(success)}/{count}, {len(labels)} steps, noise={noise}", flush=True)
