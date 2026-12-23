"""Continuous-control PPO with optional supervised initialization.

Policy inference is self-contained. Mirroring only changes coordinate systems.
It never computes desired joints, grasps or target motions.
"""
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import REACH, LIFT, DRAWER


def mlp(inputs, outputs):
    net = nn.Sequential(nn.Linear(inputs, 128), nn.SiLU(), nn.Linear(128, 128),
                        nn.SiLU(), nn.Linear(128, outputs))
    nn.init.orthogonal_(net[-1].weight, .02)
    nn.init.zeros_(net[-1].bias)
    return net


class Agent(nn.Module):
    def __init__(self, task, obs_dim, act_dim, std=.06):
        super().__init__()
        self.task = task
        self.dims = (obs_dim, act_dim)
        n = 12 if task == DRAWER else obs_dim
        self.actor = mlp(27, 7) if task == REACH else mlp(n, act_dim)
        if task == DRAWER:
            # Match the width and normalization of the existing wrist-feature HIL actor.
            self.actor = nn.Sequential(
                nn.Linear(n, 256), nn.LayerNorm(256), nn.Tanh(),
                nn.Linear(256, 384), nn.LayerNorm(384), nn.SiLU(),
                nn.Linear(384, 256), nn.LayerNorm(256), nn.SiLU(),
                nn.Linear(256, act_dim))
        self.critic = mlp(n, 1)
        self.log_std = nn.Parameter(torch.full((act_dim,), math.log(std)))
        self.register_buffer("mirror", torch.tensor([-1.] * 7 + [1.]))
        self.register_buffer("center", torch.zeros(n))
        self.register_buffer("scale", torch.ones(n))

    def canonical(self, x):
        if self.task == DRAWER:
            # Reconstruct the last motor commands and the two projected handle markers.
            return torch.cat([x[..., :8] + .1 * x[..., 16:24], x[..., 24:26], x[..., 27:29]], -1)
        if self.task == REACH:
            return x
        # Exchange both arms and express the right-hand scene in left-hand coordinates.
        right = x[..., 48:49] < 0
        state = x[..., :48].unflatten(-1, (3, 2, 8))
        mirrored = (state.flip(-2) * self.mirror).flatten(-3)
        objects = x[..., 49:58].unflatten(-1, (3, 3))
        reflected = objects * x.new_tensor([1, -1, 1])
        other = torch.cat((mirrored, -x[..., 48:49], reflected.flatten(-2), x[..., 58:]), -1)
        return torch.where(right, other, x)

    @torch.no_grad()
    def fit_scaling(self, x):
        if self.task == DRAWER:
            x = self.canonical(x)
            self.center.copy_(x.mean(0))
            self.scale.copy_(x.std(0, unbiased=False).clamp_min(.035).reciprocal())
        if self.task == LIFT:
            x = self.canonical(x)
            self.center.copy_(x.mean(0))
            std = x.std(0, unbiased=False).clamp_min(.15)
            # A stationary non-grasping arm has near-zero variance. Do not amplify sensor noise.
            std[:16].clamp_(max=.3)
            self.scale.copy_(std.reciprocal())

    def features(self, x):
        return ((self.canonical(x) - self.center) * self.scale).clamp(-6, 6)

    def mean(self, x):
        z = self.features(x)
        if self.task == REACH:
            pair = self.actor(z.unflatten(-1, (2, 27)))
            return torch.cat((pair[..., 0, :], -pair[..., 1, :]), dim=-1)
        raw = self.actor(z)
        if self.task == DRAWER:
            return raw
        other = raw.unflatten(-1, (2, 8)).flip(-2) * self.mirror
        return torch.where(x[..., 48:49] < 0, other.flatten(-2), raw)

    def value(self, x):
        return self.critic(self.features(x)).squeeze(-1)

    def log_prob(self, mean, raw):
        # Work with the sampled pre-tanh variable. The Jacobian cancels in the PPO ratio.
        z = (raw - mean) / self.log_std.exp()
        return (-.5 * z.square() - self.log_std - .5 * math.log(2 * math.pi)).sum(-1)

    @torch.no_grad()
    def predict(self, x):
        obs = torch.as_tensor(x, device=self.center.device, dtype=torch.float32)
        return self.mean(obs).tanh().cpu().numpy()

    def save(self, path, stage, steps):
        path = Path(path)
        tmp = path.with_suffix(".tmp")
        torch.save(dict(format=1, task=self.task, dims=self.dims, stage=stage,
                        steps=steps, state=self.state_dict()), tmp)
        tmp.replace(path)


def load(path, task, dims, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    if ckpt["format"] != 1 or ckpt["task"] != task or tuple(ckpt["dims"]) != tuple(dims):
        raise ValueError("Checkpoint does not match this task or its observation/action space")
    agent = Agent(task, *dims).to(device)
    agent.load_state_dict(ckpt["state"], strict=True)
    agent.eval()
    return agent, {k: ckpt[k] for k in ("task", "stage", "steps")}


def read_expert(path, agent):
    with np.load(path, allow_pickle=False) as data:
        if str(data["task"]) != agent.task:
            raise ValueError("Wrong demonstration task")
        x, y = [torch.as_tensor(data[k], device=agent.center.device, dtype=torch.float32)
                for k in ("obs", "label")]
        if agent.task == DRAWER:
            # Smooth ten commands, padding with zero change at the episode boundary.
            end = np.flatnonzero(data["end"])
            if not len(end) or end[-1] != len(x) - 1:
                raise ValueError("Incomplete drawer demonstration")
            samples = torch.arange(len(x), device=y.device)
            last = torch.as_tensor(end, device=y.device)
            stop = torch.minimum(samples + 10, last[torch.searchsorted(last, samples)] + 1)
            total = torch.cat((y.new_zeros((1, 8)), y.cumsum(0)))
            y = (total[stop] - total[samples]) / 10.
    if (x.ndim != 2 or y.ndim != 2 or len(x) != len(y) or len(x) < 1
            or (x.shape[1], y.shape[1]) != agent.dims or not torch.isfinite(x).all()
            or not torch.isfinite(y).all() or y.abs().max() > 1):
        raise ValueError("Invalid demonstrations")
    return x, y


def imitate(agent, expert, steps):
    x, y = expert
    agent.fit_scaling(x)
    if agent.task == DRAWER:
        opt = torch.optim.Adam(agent.actor.parameters(), lr=.0007)
        lr = torch.optim.lr_scheduler.MultiStepLR(opt, [steps // 2, steps * 4 // 5], gamma=.24)
        size = 128
    else:
        opt = torch.optim.AdamW(agent.actor.parameters(), lr=.002, weight_decay=1e-5)
        lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.0001)
        size = 192
    for _ in range(steps):
        idx = torch.randint(len(x), (size,), device=x.device)
        if agent.task == DRAWER:
            # Denoising supervision. Perturb measured commands, keeping the future target fixed.
            z = agent.features(x[idx])
            noise = torch.randn_like(z) * z.new_tensor([.003] * 8 + [.0007] * 4)
            correction = noise[:, :8] / z.new_tensor([.16] * 7 + [.28])
            predicted = agent.actor(z + noise * agent.scale).tanh()
            loss = (predicted - y[idx] + correction).square().mean()
        else:
            loss = (agent.mean(x[idx]).tanh() - y[idx]).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        lr.step()
    with torch.no_grad():
        return float((agent.mean(x).tanh() - y).square().mean())
