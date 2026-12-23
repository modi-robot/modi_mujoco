"""First right-only holds reached by a frozen PPO policy from moving-belt resets.

Each entry is a reset state, never a future command or target. The previous
action and motor targets are part of the observation at the handover.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
if __package__:
    from .motor import needs_filter, smooth_commands
else:
    from motor import needs_filter, smooth_commands

from train import LineTask, load_policy, make_policy, runtime_options


FIELDS = ("states", "controls", "sensor", "cmd", "prev", "slot", "belt_v",
          "age", "stage", "timer", "stable", "lost", "peak", "returns", "mode")


def load_bank(path):
    """Load once before repeated restores. All tensors are stored as NumPy arrays."""
    with np.load(path, allow_pickle=False) as src:
        return {key: src[key] for key in src.files}


def restore(env, ids, bank, rows):
    """Restore complete stage-4 state. Assign a curriculum mode *after* calling."""
    ids = torch.as_tensor(ids, dtype=torch.long, device="cpu").reshape(-1)
    rows = np.asarray(rows, dtype=np.int64).reshape(-1)
    if len(ids) != len(rows):
        raise ValueError("Expected one bank row per environment index")
    if not len(ids):
        return
    if not np.all(bank["stage"][rows] == 4):
        raise ValueError("Only right-only hold states are accepted")
    for name in FIELDS:
        target = getattr(env, name)
        data = bank[name][rows]
        if isinstance(target, torch.Tensor):
            target[ids] = torch.as_tensor(data, dtype=target.dtype, device=target.device)
        else:
            target[ids.numpy()] = data
    env.refresh()


@torch.no_grad()
def collect(args):
    net = make_policy(args)
    meta = load_policy(net, args.weights)
    net.eval()
    env = LineTask(args.count, args.device, 0, args.threads)
    env.restart(env.row, 1.)
    args.out.mkdir(exist_ok=False, parents=True)
    active = torch.ones(args.count, dtype=torch.bool)
    best = torch.zeros(args.count, dtype=torch.long)
    records = []
    for _ in range(820):
        action = net.act(env.observe(), deterministic=True)[0]
        if needs_filter(meta):
            action = smooth_commands(action, env.prev)
        _, terminal, truncated, _ = env.step(action)
        done = (terminal | truncated).cpu()
        best[active] = env.stage[active]
        hit = active & ~done & (env.stage == 4)
        if hit.any():
            ids = torch.nonzero(hit).flatten().numpy()
            row = {name: np.asarray(getattr(env, name))[ids] for name in FIELDS}
            row.update(episode=ids, obs=env.observe().cpu().numpy()[ids])
            records.append(row)
        active &= ~(done | hit)
        if not active.any():
            break
        # Inactive rollouts are never scored again. Reset terminated rows so
        # no stage-7 row can enter LineTask.score on a subsequent tick.
        if done.any():
            env.restart(torch.nonzero(done).flatten(), 1.)
    if not records:
        raise RuntimeError("No full-belt PPO episode reached stage 4")
    bank = {k: np.concatenate([row[k] for row in records]) for k in records[0]}
    count = len(bank["states"])
    ids = env.row[:count]
    restore(env, ids, bank, np.arange(count))
    np.testing.assert_array_equal(env.observe().cpu().numpy()[:count], bank["obs"])
    for name in FIELDS:
        np.testing.assert_array_equal(np.asarray(getattr(env, name))[:count], bank[name])
    np.savez_compressed(args.out / "bank.npz", **bank)
    info = dict(weights=str(args.weights), iteration=meta["iteration"], seed=args.seed,
                trials=args.count, saved=count, restored_exactly=True,
                reached=[int((best >= j).sum()) for j in range(1, 5)],
                age_range=[int(bank["age"].min()), int(bank["age"].max())])
    (args.out / "meta.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    runtime_options(parser, count=192, seed=19211)
    parser.add_argument("--weights", type=Path, required=True)
    collect(parser.parse_args())
