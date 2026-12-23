"""Harvest intact post-pickup states, never actions to imitate, from the PPO policy."""
import argparse
from pathlib import Path
import json
import numpy as np
import torch
from train import make_policy, load_policy, runtime_options, LineTask

@torch.no_grad()
def collect(args):
    args.out.mkdir(exist_ok=False, parents=True)
    net = make_policy(args)
    meta = load_policy(net, args.weights)
    n = args.count
    env = LineTask(n, args.device, 0, args.threads)
    env.restart(env.row, 1.)
    active = np.ones(n, dtype=bool)
    candidates, gaps = [], []
    for t in range(306):
        _, term, trunc, _ = env.step(net.act(env.observe(), deterministic=True)[0])
        active &= ~(term | trunc).cpu().numpy()
        pad, _, _ = env.contact_forces()
        dist = (env.targets - env.palms_xyz).norm(dim=2)
        valid = (active & (env.stage == 2).numpy() & (env.lost == 0).numpy()
                 & (pad[:, 0].amin(1) > .04).numpy() & (dist[:, 0] < .023).numpy())
        if valid.any():
            candidates.append(np.column_stack((env.states, env.sensor, env.cmd, env.prev,
                                               env.slot, env.belt_v, env.timer))[valid])
            gaps.append(dist[valid, 1].numpy())
        done = (term | trunc).nonzero().flatten()
        if len(done):
            env.restart(done, 1.)
    flat, gap = np.concatenate(candidates), np.concatenate(gaps)
    rng = np.random.default_rng(args.seed)
    masks = [gap < .04, (.04 <= gap) & (gap < .095), (.095 <= gap) & (gap < .18), gap >= .18]
    rows = [rng.choice(np.where(mask)[0], 1024, replace=mask.sum() < 1024) for mask in masks if mask.any()]
    ids = np.concatenate(rows)
    np.savez_compressed(args.out / "lifts.npz", frames=flat[ids], gap=gap[ids])
    info = dict(source=str(args.weights), iteration=meta["iteration"], seed=args.seed,
                trials=n, available=[int(x.sum()) for x in masks], saved=len(ids))
    print(info)
    (args.out / "meta.json").write_text(json.dumps(info)+"\n")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    runtime_options(p, count=192, seed=14341)
    p.add_argument("--weights", type=Path, required=True)
    collect(p.parse_args())
