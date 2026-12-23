"""Fixed policy diagnostic with the part already held by the left gripper.

Use eval.py for full conveyor success. This sweep includes no starts where
the right hand is already gripping, and does not call the training reward.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from train import LineTask, load_policy, make_policy, runtime_options
from bridge_reset import make_bridge_bank


@torch.no_grad()
def run(args):
    net = make_policy(args)
    meta = load_policy(net, args.weights)
    net.eval()
    args.out.mkdir(parents=True, exist_ok=False)
    groups = torch.tensor([0, 1, 3, 6, 12, 24, 48, 64])
    idx = groups.repeat_interleave(args.count)
    n = len(idx)
    env = LineTask(n, args.device, 0, args.threads)
    env.mode[:] = 2
    env.restart(env.row, 1.)
    arm, pos, frame = [torch.from_numpy(x)[idx] for x in make_bridge_bank(env.model)]
    env.states[:, 1:8] = arm[:, 0].numpy()
    env.states[:, 14:21] = arm[:, 1].numpy()
    env.states[:, 28:31] = pos.numpy()
    grip = .31 + .21 * torch.rand(n)
    env.states[:, 21:27] = grip[:, None].numpy()
    env.sensor[:, :14] = frame
    env.refresh()
    env.cmd[:] = env.q
    env.cmd[:, 7] = .666
    gap = (env.targets - env.palms_xyz).norm(dim=2)[:, 1] * 1000
    slots = env.slot.tolist()
    speeds = env.belt_v[:, 0].tolist()
    episode_end = torch.zeros(n, dtype=torch.int32)
    transfer_at = torch.zeros_like(episode_end)
    shared = torch.zeros(n, dtype=torch.bool)
    sustained = torch.zeros_like(episode_end)
    trace = []
    for t in range(1, 402):
        active = episode_end == 0
        _, term, trunc, _ = env.step(net.act(env.observe(), deterministic=True)[0])
        shared |= active & (env.stage >= 3)
        transfer_at[(transfer_at == 0) & active & (env.stage >= 4)] = t
        force, mount, belt = env.contact_forces()
        right_ok = ((force[:, 1].amin(1) > .04)
                    & ((env.targets[:, 1] - env.palms_xyz[:, 1]).norm(dim=1) < .023))
        left_clear = (force[:, 0].amax(1) < .02) & (env.q[:, 7] < .535)
        free = (mount < .03) & (belt < .03) & (env.ends()[:, :, 2].amin(1) > .611)
        # Count only consecutive, immediately subsequent, unsupported holds.
        good = active & (transfer_at > 0) & (t > transfer_at) & right_ok & left_clear & free
        sustained[good & (sustained == t - transfer_at - 1)] += 1
        done = (term | trunc).cpu()
        end = done | ((transfer_at > 0) & (t >= transfer_at + 40))
        episode_end[active & end] = t
        trace.append(np.column_stack((*env.frame(), env.stage.numpy(), force.flatten(1).numpy())))
        if episode_end.all():
            break
        if done.any():
            env.restart(done.nonzero().flatten(), 1.)
    if not episode_end.all():
        raise RuntimeError("Incomplete handoff trials")
    rows = []
    for j in groups:
        subset = idx == j
        rows.append(dict(gap_mm=round(gap[subset].mean().item(), 2), count=int(subset.sum()),
                         shared=int(shared[subset].sum()), handoff=int((transfer_at[subset] > 0).sum()),
                         held_half_second=int((sustained[subset] >= 28).sum())))
    # Pick the farthest sustained success. Otherwise show the farthest
    # handoff or closest start; never infer rates from the selected video.
    score = ((sustained >= 28).int() * 10000 + (transfer_at > 0).int() * (idx+100)
             + shared.int() - 0.0001 * idx)
    i = int(score.argmax())
    frames = []
    for k in range(int(episode_end[i])):
        v = trace[k][i]
        frames.append(dict(t=round((k+1)*env.period, 5), q=[v[:26].tolist()],
                           p=[v[26:29].tolist()], r=[v[29:33].tolist()],
                           stage=int(v[33]), forces=v[34:].tolist()))
    summary = dict(test="left_already_holding", iteration=meta["iteration"],
                   seed=args.seed, rows=rows, example=i,
                   initial_gap_mm=round(gap[i].item(), 2), transfer_step=int(transfer_at[i]),
                   sustained_s=round(sustained[i].item()*env.period, 3))
    sample = dict(**summary, engine="mujoco", frames=frames, speed=speeds[i], slot=slots[i],
                  names=list(env.names))
    for key, data in (("summary", summary), ("sample", sample)):
        (args.out / (key+".json")).write_text(json.dumps(data, allow_nan=False)+"\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    runtime_options(parser, count=16, seed=91336)
    parser.add_argument("--weights", type=Path, required=True)
    config = parser.parse_args()
    if min(config.count, config.threads) < 1:
        parser.error("Require positive count per group and threads")
    run(config)
