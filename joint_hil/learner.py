"""单机异步 LeRobot SAC。采样和人工纠偏独立于梯度更新，每个新转移最多允许一次更新。"""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn.functional as F
import lerobot
from lerobot.rl.algorithms.sac.sac_algorithm import SACAlgorithm
from lerobot.rl.algorithms.sac.configuration_sac import SACAlgorithmConfig
from lerobot.rl.data_sources.data_mixer import OnlineOfflineMixer
from hil_sac import add, memory
from learn import demonstrations
from joint import ACTION, OBS_STATE, Player, digest, mean, norm, policy, save, log, write


class JointSAC(SACAlgorithm):
    def __init__(self, net, corrections, smooth_drawer=False):
        cfg = SACAlgorithmConfig.from_policy_config(net.config)
        cfg.actor_lr = 2.e-6 if smooth_drawer else 4.e-6
        cfg.critic_lr = .00025
        cfg.temperature_lr = .00006
        cfg.temperature_init = .001
        cfg.discount = .995
        cfg.target_entropy = -1.8125 * net.config.output_features[ACTION].shape[0]
        super().__init__(net, cfg)
        assert cfg.num_critics == 2 and cfg.utd_ratio == 1 and cfg.policy_update_freq == 1
        self.make_optimizers_and_scheduler()
        self.corrections = corrections
        self.smooth_drawer = smooth_drawer
        self.prior = deepcopy(net).eval().requires_grad_(False)
        self.values = {}

    def _compute_loss_actor(self, batch):
        # 先计算真正的熵正则化 SAC 目标，再用示范约束早期关节漂移。
        sac = super()._compute_loss_actor(batch)
        x = batch['state'][OBS_STATE]
        a = mean(self.policy, x)
        n = len(x)//2
        with torch.no_grad():
            ref = mean(self.prior, x)
        # 抽屉的模仿模型学的是未来十步的平均速度。保留其平滑先验，
        # 不用单帧标签拉回。双 Q 仍用真实执行的动作及真实奖励。
        target = ref[n:] if self.smooth_drawer else batch[ACTION][n:]
        bc = F.mse_loss(a[n:], target)
        delta = a - ref
        frac = min(self._optimization_step/60000., 1.)
        penalty = (420.-250.*frac)*bc
        penalty += (180.-150.*frac)*(delta.square().mean()+.6*delta[:, 7::8].square().mean())
        if len(self.corrections):
            h = self.corrections.sample(32)
            penalty += 120.*F.mse_loss(mean(self.policy, h['state'][OBS_STATE]), h[ACTION])
        self.values = dict(sac=float(sac.detach()), imitation=float(bc.detach()),
                           regularization=float(penalty.detach()))
        return sac + penalty


def train(out, limit):
    torch.set_num_threads(1)
    device = 'cuda:0'
    actor = Player(out/'bc.pt')
    meta = actor.meta
    torch.manual_seed(meta['seed']+1)
    model = policy(len(meta['center']), meta['dim'], device)
    model.actor.load_state_dict(actor.net.actor.state_dict())
    name, data = demonstrations(out)
    assert name == 'j_'+out.name and meta['demo_sha256'] == digest(out/'demo.json')
    for folder in ('inbox', 'online', 'human'):
        (out/folder).mkdir(exist_ok=True)
    online, offline, corrections = [memory(n, device) for n in (120000, 130000, 20000)]
    algo = JointSAC(model, corrections, meta.get('joint_horizon') == 10)
    status = dict(task=out.name, demo_steps=len(data[0]), steps=0, updates=0, limit=limit,
                  human_steps=0, episodes=0, successes=0, device=device, lerobot=lerobot.__version__,
                  batch=256, online_ratio=.5, started=time.time(), actor_updates=0)

    def insert(x, a, y, reward, done, human=None, truncated=None):
        x = torch.from_numpy(norm(x, meta))
        y = torch.from_numpy(norm(y, meta))
        a = torch.as_tensor(a, dtype=torch.float32)
        assert torch.isfinite(x).all() and torch.isfinite(y).all() and torch.isfinite(a).all()
        assert (a.abs() <= 1.00001).all() and np.isfinite(reward).all()
        for i, (u, b, v, r, end) in enumerate(zip(x, a, y, reward.reshape(-1), done.reshape(-1), strict=True)):
            row = (u, b, r, v, end, False if truncated is None else bool(truncated[i]))
            add(offline if human is None else online, *row)
            if human is not None and human[i]:
                add(offline, *row)
                add(corrections, *row)
                status['human_steps'] += 1

    insert(*data)
    checkpoint = out/'train.pt'
    if checkpoint.exists():
        ck = torch.load(checkpoint, map_location='cpu', weights_only=True)
        assert ck['bc'] == digest(out/'bc.pt')
        model.load_state_dict(ck['policy'])
        algo.load_state_dict(ck['sac'], device=device)
        for key, opt in algo.optimizers.items():
            opt.load_state_dict(ck['optimizers'][key])
        status.update(updates=ck['updates'], actor_updates=ck['updates'], started=ck['started'])
        algo._optimization_step = status['updates']
        torch.set_rng_state(ck['torch_rng'])
        torch.cuda.set_rng_state(ck['cuda_rng'])

    def ingest(path):
        manual = path.name.startswith('human_')
        with np.load(path, allow_pickle=False) as pack:
            insert(pack['obs'], pack['action'], pack['next_obs'], pack['reward'], pack['done'],
                   pack['human'], pack.get('truncated'))
            status['steps'] += len(pack['obs'])
            if not manual:
                status['episodes'] += 1
                status['successes'] += int(pack['success'])
                status['reward'] = float(pack['reward'].sum())
                status['last_stage'] = int(pack['stage'][-1])
        if path.parent.name == 'inbox':
            target = out/('human' if manual else 'online')/path.name
            assert not target.exists()
            path.replace(target)

    for path in sorted((out/'online').glob('*.npz'))+sorted((out/'human').glob('*.npz')):
        ingest(path)
    assert status['updates'] <= status['steps']
    # 直接同步采样，避免 CPU 端预取线程随机数干扰恢复。
    mix = OnlineOfflineMixer(online, offline, .5)
    batches = iter(lambda: mix.sample(256), None)

    def publish():
        tick = status['updates']
        status.update(stamp=time.time(), alpha=algo.temperature)
        params = dict(meta, actor=model.actor.state_dict(), updates=tick, steps=status['steps'],
                      human_steps=status['human_steps'])
        save(out/'latest.pt', params)
        if tick > 0 and tick%2500 == 0:
            save(out/f'actor_{tick:06d}.pt', params)
        write(out/'status.json', status)

    def persist():
        save(checkpoint, dict(policy=model.state_dict(), sac=algo.state_dict(),
                              optimizers={k:v.state_dict() for k,v in algo.optimizers.items()},
                              torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(),
                              updates=status['updates'], started=status['started'], bc=digest(out/'bc.pt')))

    print('READY', status, torch.cuda.get_device_name(), flush=True)
    publish()
    while status['updates'] < limit and not (out/'STOP').exists():
        for path in sorted((out/'inbox').glob('*.npz')):
            ingest(path)
        if len(online) < 128 or status['updates'] >= status['steps']:
            time.sleep(.03)
            continue
        for _ in range(min(25, status['steps']-status['updates'], limit-status['updates'])):
            stats = algo.update(batches)
            status['updates'] += 1
            status['actor_updates'] += int('loss_actor' in stats.losses)
            status.update(critic=float(stats.losses['loss_critic']), actor_loss=float(stats.losses['loss_actor']),
                          **algo.values)
            if not np.isfinite([status['critic'], status['actor_loss']]).all():
                raise FloatingPointError(status)
            tick = status['updates']
            if tick%50 == 0:
                publish()
            if tick%100 == 0:
                log(out/'metrics.jsonl', status)
            if tick%500 == 0:
                persist()
                print(status, flush=True)
    publish()
    persist()
    if status['updates'] == limit:
        write(out/'finished.json', status)
    print('STOP', status, flush=True)


if __name__ == '__main__':
    p = ArgumentParser()
    p.add_argument('run', type=Path)
    p.add_argument('--limit', type=int, default=200000)
    cfg = p.parse_args()
    train(cfg.run, cfg.limit)
