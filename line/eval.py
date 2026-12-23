"""Evaluate one randomized full episode per MuJoCo environment with frozen weights."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
if __package__:
    from .motor import needs_filter, smooth_commands
else:
    from motor import needs_filter, smooth_commands

if __package__:
    from .train import LineTask, load_policy, make_policy, runtime_options
else:
    from train import LineTask, load_policy, make_policy, runtime_options


@torch.no_grad()
def run(args):
    n = args.count
    net = make_policy(args)
    meta = load_policy(net, args.weights)
    net.eval()
    env = LineTask(n, args.device, 0, args.threads)
    args.out.mkdir(parents=True, exist_ok=False)
    env.restart(env.row, 1.)
    initial = env.states.copy()
    controls, sensors, states = [], [], []
    decisions = []
    env.record_peaks = True
    load = np.zeros((n,3))
    right = np.zeros(n, dtype=int)
    nearest = np.full(n, np.inf)
    trace = []
    stop = np.zeros(n, dtype=int)
    best = np.zeros(n, dtype=int)
    # Distance between pad centre and grasp point, not a surface clearance.
    # Only include frames of the first episode with a left-hand grasp.
    closest = np.full(n, np.inf)
    returns = np.zeros(n)
    slots = env.slot.tolist()
    speeds = env.belt_v[:, 0].tolist()
    for t in range(1, 821):
        observation = env.observe()
        raw = net.act(observation, deterministic=True)[0]
        action = raw
        if needs_filter(meta):
            action = smooth_commands(action, env.prev)
        decisions.append(torch.cat((observation.cpu(),raw.cpu(),action.cpu()),dim=1).numpy())
        reward, term, trunc, _ = env.step(action)
        done = term | trunc
        active = stop == 0
        stage = env.stage.cpu().numpy()
        returns[active] += reward.cpu().numpy()[active]
        pad, _, _ = env.contact_forces()
        load[active] = np.maximum(load[active], env.peaks[active])
        controls.append(env.cmd.numpy().copy())
        states.append(env.states.copy())
        _, support, _ = env.contact_forces()
        sensors.append(np.column_stack((pad.flatten(1).numpy(), support.numpy(), reward.cpu().numpy())))
        solo = active & (stage >= 4) & (pad[:,1].amin(-1)>.04).numpy() & (pad[:,0].amax(-1)<.02).numpy()
        right[solo] += 1
        xy = (env.ends()-env.slot[:,None]-env.inserts)[:,:,:2].norm(dim=-1).amax(1).numpy()
        nearest[solo] = np.minimum(xy[solo], nearest[solo])
        distance = (env.targets - env.palms_xyz).norm(dim=2)
        holding = (pad[:, 0].amin(-1) > .04) & (distance[:, 0] < .023)
        passing = active & (stage >= 2) & (stage <= 3) & holding.numpy()
        closest[passing] = np.minimum(closest[passing], distance[:, 1].numpy()[passing])
        best[active] = np.maximum(best[active], stage[active])
        stop[active & done.cpu().numpy()] = t
        # Copy the current state before a per-environment reset can mutate it.
        q, p, r = env.frame()
        trace.append(np.concatenate((q, p, r, stage[:, None]), axis=1))
        if stop.all():
            break
        ids = done.nonzero().flatten()
        if len(ids):
            env.restart(ids, 1.)
    if not stop.all():
        raise RuntimeError("Evaluation reached 820 steps with unfinished episodes")

    # The sample illustrates the furthest stage. The summary includes every
    # first episode, so a selected replay is never the success-rate estimate.
    example = int((best*1000 + right).argmax())
    frames = []
    for k in range(stop[example]):
        row = trace[k][example]
        force = sensors[k][example]
        frames.append(dict(t=round((k+1)*env.period, 5), q=[row[:26].tolist()],
                           forces=force[:4].tolist(),socket_force=float(force[4]),reward=float(force[5]),
                           right_only=bool(force[:2].max()<.02 and force[2:4].min()>.04 and row[33]>=4),
                           p=[row[26:29].tolist()], r=[row[29:33].tolist()], stage=int(row[33])))
    result = dict(engine="mujoco", iteration=meta["iteration"], train_steps=meta["train_steps"],
                  seed=args.seed, episodes=n, reached=[int((best >= j).sum()) for j in range(1, 8)],
                  by_episode=best.tolist(), example=example, control_period=env.period)
    mm = closest[np.isfinite(closest)] * 1000
    result.update(mean_return=round(float(returns.mean()), 4),
                  passing_episodes=len(mm),
                  median_nearest_right_mm=round(float(np.median(mm)), 2) if len(mm) else None,
                  nearest_right_under_23mm=int((mm < 23).sum()))
    result.update(peak_force_N=load.max(0).round(3).tolist(), median_peak_N=np.median(load,0).round(3).tolist(),
                  right_only_steps=int(right[example]),nearest_slot_mm=round(float(nearest.min())*1000,3)
                  if np.isfinite(nearest.min()) else None)
    stages = np.array([f["stage"] for f in frames])
    hand = np.flatnonzero(stages>=4)
    np.savez_compressed(args.out/'audit.npz',initial=initial[example],states=np.asarray(states)[:stop[example],example],
                        control=np.asarray(controls)[:stop[example],example],stages=stages,
                        decisions=np.asarray(decisions)[:stop[example],example],
                        hand=(int(hand[0])+1) if len(hand) else 0,slot=slots[example],speed=speeds[example])
    result.update(motor_filter=needs_filter(meta), weights=str(args.weights))
    sample = dict(engine="mujoco", label="纯 PPO · 完成" if best[example]==7 else "纯 PPO · 未完成",
                  verified=bool(best[example]==7),seed=args.seed,
                  frames=frames, speed=speeds[example], slot=slots[example],
                  names=list(env.names), iteration=meta["iteration"], example=example)
    for name, data in (("summary", result), ("sample", sample)):
        (args.out / f"{name}.json").write_text(json.dumps(data, allow_nan=False) + "\n")
    print("FROZEN", result, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    runtime_options(parser, count=128, seed=80321)
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    if args.count < 1 or args.threads < 1:
        parser.error("Require positive count and threads")
    run(args)


if __name__ == "__main__":
    main()
