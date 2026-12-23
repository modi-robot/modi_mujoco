"""独立的 CPU MuJoCo 采样器。每回合加载最新策略，结果与人工接管分开落盘。"""
import argparse
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from joint import environment, Player, log, write

FIELDS = ('obs', 'action', 'next_obs', 'reward', 'done', 'human', 'proposal', 'stage', 'truncated')


def collect(out, explore):
    torch.set_num_threads(1)
    actor = Player(out / 'latest.pt')
    env = environment(actor.meta['task'])
    seq = max([0] + [int(p.stem) for d in ('inbox', 'online') for p in (out/d).glob('[0-9]*.npz')])
    while not (out / 'STOP').exists() and not (out / 'finished.json').exists():
        # 不允许采样端在旧权重下无限积压待学习的经验。
        status = json.loads((out / 'status.json').read_text())
        if any((out / 'inbox').glob('*.npz')) or status['steps']-status['updates'] > 400:
            time.sleep(.1)
            continue
        actor.load(out / 'latest.pt')
        seq += 1
        seed = 300000 + seq
        rng = np.random.default_rng(seed+actor.meta['seed'])
        x = env.reset(seed)
        rows = []
        for k in range(env.horizon):
            pred = actor(x)
            a = np.clip(pred+rng.normal(0., explore, env.dim), -1., 1.).astype('f')
            y, r, done, info = env.step(a)
            cut = done and not info['success'] and k+1 == env.horizon
            rows.append((x.copy(), a, y.copy(), r, done and not cut, False, pred, info['stage'], cut))
            x = y
            if done:
                break
        assert done and np.isfinite(x).all()
        record = dict(zip(FIELDS, map(np.asarray, zip(*rows)), strict=True))
        target = out / 'inbox' / f'{seq:08d}.npz'
        tmp = target.with_suffix('.part')
        stats = dict(seed=seed, episode=seq, steps=len(rows), weight=actor.meta['updates'],
                     success=bool(info['success']), stage=int(info['stage']),
                     reward=float(np.sum(record['reward'])), stamp=time.time())
        with tmp.open('wb') as f:
            np.savez(f, **record, seed=seed, weight=actor.meta['updates'], success=stats['success'])
        tmp.replace(target)
        log(out / 'episodes.jsonl', stats)
        write(out / 'actor.json', stats)
        if seq%10 == 1:
            print(stats, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('run', type=Path)
    p.add_argument('--explore', type=float, default=.009)
    a = p.parse_args()
    collect(a.run, a.explore)
