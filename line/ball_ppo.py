"""CoArm7 抛接球用的连续动作 PPO。所有环境并行计算，时间轴在前。"""
import math
from pathlib import Path

import torch
from torch import nn


def _mlp(inputs, hidden, outputs, final_gain):
    layers = []
    for width in hidden:
        layers.extend((nn.Linear(inputs, width), nn.Tanh()))
        inputs = width
    layers.append(nn.Linear(inputs, outputs))
    for layer in layers:
        if isinstance(layer, nn.Linear):
            gain = final_gain if layer is layers[-1] else math.sqrt(2)
            nn.init.orthogonal_(layer.weight, gain)
            nn.init.zeros_(layer.bias)
    return nn.Sequential(*layers)


class PPO(nn.Module):
    """act 返回 [-1, 1] 动作、联合对数概率和价值。环境负责映射到物理单位。"""

    def __init__(self, obs_dim, act_dim, device, lr=3e-4, gamma=0.99, gae_lambda=0.95,
                 clip=0.2, epochs=4, minibatches=4, init_std=0.5, learn_std=True,
                 ent_coef=0.001, vf_coef=0.5, max_grad_norm=1.0, hidden=(128, 128),
                 normalize_obs=True):
        super().__init__()
        if min(obs_dim, act_dim, epochs, minibatches, init_std) <= 0:
            raise ValueError('维度、训练轮数、批次数和初始标准差必须为正')
        self.obs_dim, self.act_dim = obs_dim, act_dim
        self.settings = dict(gamma=gamma, gae_lambda=gae_lambda, clip=clip, epochs=epochs,
                             minibatches=minibatches, ent_coef=ent_coef, vf_coef=vf_coef,
                             max_grad_norm=max_grad_norm, normalize_obs=normalize_obs,
                             learn_std=learn_std)
        self.actor = _mlp(obs_dim, hidden, act_dim, 0.01)
        self.critic = _mlp(obs_dim, hidden, 1, 1.0)
        self.log_std = nn.Parameter(torch.full((act_dim,), math.log(init_std)), requires_grad=learn_std)
        self.register_buffer('obs_mean', torch.zeros(obs_dim))
        self.register_buffer('obs_var', torch.ones(obs_dim))
        self.register_buffer('obs_count', torch.zeros(()))
        self.to(device)
        self.optimizer = torch.optim.Adam(self.parameters(), lr=lr, eps=1e-5)

    @torch.no_grad()
    def update_obs_stats(self, obs):
        """合并两批均值和方差。只在第一轮之前或整轮优化结束后调用。"""
        if not self.settings['normalize_obs']:
            return
        samples = obs.reshape(-1, self.obs_dim)
        var, mean = torch.var_mean(samples, dim=0, unbiased=False)
        diff = mean - self.obs_mean
        self.obs_count.add_(len(samples))
        weight = len(samples) / self.obs_count
        self.obs_mean.add_(diff * weight)
        self.obs_var.lerp_(var, weight).add_(diff.square() * weight * (1 - weight))

    def _normalize(self, obs):
        if not self.settings['normalize_obs']:
            return obs
        scaled = (obs - self.obs_mean) * self.obs_var.clamp_min(1e-4).rsqrt()
        return scaled.clamp(-10, 10)

    def _log_prob(self, mean, action):
        # 反解 tanh 之前的高斯样本，并计入变量代换的雅可比行列式。
        raw = torch.atanh(action)
        z = (raw - mean) * (-self.log_std).exp()
        log_density = -0.5 * (z.square() + math.log(2 * math.pi)) - self.log_std
        return (log_density - torch.log1p(-action.square())).sum(dim=-1)

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        x = self._normalize(obs)
        mean = self.actor(x)
        raw = mean if deterministic else mean + self.log_std.exp() * torch.randn_like(mean)
        action = raw.tanh().clamp(-1 + 1e-6, 1 - 1e-6)
        return action, self._log_prob(mean, action), self.critic(x).squeeze(-1)

    @torch.no_grad()
    def value(self, obs):
        return self.critic(self._normalize(obs)).squeeze(-1)

    @torch.no_grad()
    def _gae(self, rewards, values, next_values, terminated, truncated):
        # 超时可计入末帧估值。重置后的新回合不向上一回合传播优势。
        gamma = self.settings['gamma']
        terminal = terminated.bool()
        carry = (~(terminal | truncated.bool())) * (gamma * self.settings['gae_lambda'])
        delta = rewards + gamma * next_values.masked_fill(terminal, 0) - values
        adv = torch.empty_like(delta)
        running = torch.zeros_like(delta[0])
        for t in reversed(range(len(delta))):
            running = delta[t] + carry[t] * running
            adv[t] = running
        return adv

    def update(self, obs, actions, logp, values, rewards, terminated, truncated, next_values):
        """输入 [T,N,D] 原始观测、[T,N,A] 实际采样动作和六组 [T,N] 标量。

        next_values[t] = value(step 后、reset 前的观测)。成功或失败用 terminated，
        只到达时间上限用 truncated。整个 rollout 和所有 minibatch 共用同一份观测统计。
        """
        shape = rewards.shape
        if (len(shape) != 2 or not rewards.numel() or obs.shape != (*shape, self.obs_dim)
                or actions.shape != (*shape, self.act_dim)
                or any(x.shape != shape for x in (logp, values, terminated, truncated, next_values))):
            raise ValueError('需要 obs[T,N,D]、actions[T,N,A] 和六组标量 [T,N]')
        cfg = self.settings
        with torch.no_grad():
            adv = self._gae(rewards, values, next_values, terminated, truncated)
            returns = (adv + values).flatten()
            advantage = (adv.flatten() - adv.mean()) / adv.std(unbiased=False).clamp_min(1e-6)
            x = self._normalize(obs).flatten(0, 1)
            action = actions.flatten(0, 1)
            old_logp = logp.flatten()
        metrics = []
        for _ in range(cfg['epochs']):
            permutation = torch.randperm(len(x), device=x.device)
            for idx in permutation.tensor_split(min(cfg['minibatches'], len(x))):
                batch = x[idx]
                log_ratio = self._log_prob(self.actor(batch), action[idx]) - old_logp[idx]
                ratio = log_ratio.exp()
                clipped = ratio.clamp(1 - cfg['clip'], 1 + cfg['clip'])
                a = advantage[idx]
                policy_loss = -torch.minimum(ratio * a, clipped * a).mean()
                value_loss = (self.critic(batch).squeeze(-1) - returns[idx]).square().mean()
                # 探索奖励采用压缩前的高斯熵。
                entropy = (self.log_std + 0.5 * math.log(2 * math.pi * math.e)).sum()
                loss = policy_loss + cfg['vf_coef'] * value_loss - cfg['ent_coef'] * entropy
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.parameters(), cfg['max_grad_norm'])
                self.optimizer.step()
                with torch.no_grad():
                    if cfg['learn_std']:
                        self.log_std.clamp_(-4, 1)
                    kl = (ratio - 1 - log_ratio).mean()
                    clip_fraction = (ratio != clipped).float().mean()
                    metrics.append(torch.stack((policy_loss, value_loss, entropy, kl, clip_fraction)))

        with torch.no_grad():
            self.update_obs_stats(obs)
            variance = returns.var(unbiased=False).clamp_min(1e-8)
            explained = 1 - adv.var(unbiased=False) / variance
            summary = torch.cat((torch.stack(metrics).mean(0),
                                 torch.stack((self.log_std.exp().mean(), explained))))
            names = ('policy_loss', 'value_loss', 'entropy', 'approx_kl',
                     'clip_fraction', 'std', 'explained_variance')
            numbers = summary.tolist()
            if not all(map(math.isfinite, numbers)):
                raise FloatingPointError(f'PPO 指标出现非有限值 {numbers}')
            return dict(zip(names, numbers))

    def save(self, path, extra=None):
        """在相同目录原子替换检查点，便于训练和只读评估并行。"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(path.suffix + '.tmp')
        torch.save(dict(model=self.state_dict(), optimizer=self.optimizer.state_dict(),
                        settings=self.settings, extra=extra or {}), temp)
        temp.replace(path)

    def load(self, path):
        data = torch.load(path, map_location=self.obs_mean.device, weights_only=True)
        self.load_state_dict(data['model'])
        self.settings.update(data['settings'])
        self.log_std.requires_grad_(self.settings['learn_std'])
        self.optimizer.load_state_dict(data['optimizer'])
        return data['extra']
