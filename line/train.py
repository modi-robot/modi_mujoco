"""Train the 16-command CoArm7 conveyor policy with MuJoCo dynamics and PPO."""
import argparse
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch

from ball_ppo import PPO
from env import LineTask

VERSION = "coarm7-conveyor-16-v1"


def runtime_options(parser, count, seed):
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=count)
    parser.add_argument("--seed", type=int, default=seed)
    parser.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 1),
                        help="Number of CPU worker threads for MuJoCo")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu",
                        help="PyTorch device for PPO. MuJoCo runs on the CPU.")
    parser.add_argument("--headless", action="store_true", help=argparse.SUPPRESS)


def make_policy(args):
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    return PPO(88, 16, args.device, hidden=(256, 192), lr=.00024, init_std=.57,
               epochs=4, minibatches=8, gamma=.996, gae_lambda=.963,
               ent_coef=.00075, normalize_obs=False)


def load_policy(net, checkpoint):
    extra = net.load(checkpoint)
    if extra.get("task") != VERSION:
        raise ValueError("Expected a 16-command CoArm7 conveyor checkpoint")
    return extra


def summarize(events, bridge=False, steady=False):
    done, mode, stage, returns, success = events.flatten(0, 1).unbind(1)
    fields = ["pinch", "lift", "shared", "handoff", "aligned", "seated", "success"]
    counts = []
    groups = [("full", 0), ("pick", 0), ("transfer", 2), ("insert", 4)]
    if bridge:
        groups.append(("paired", 2))
    if steady:
        groups.append(("postlift", 2))
        fields[-1] = "withdrawn"
    for j in range(len(groups)):
        mask = (mode == j) & done.bool()
        counts.append(torch.stack([
            mask.sum(), returns.masked_fill(~mask, 0).sum(),
            *((mask & (stage >= k)).sum() for k in range(1, 7)),
            (mask & success.bool()).sum()]))
    result = {}
    for (name, first), row in zip(groups, torch.stack(counts).tolist()):
        result[name] = dict(episodes=int(row[0]), reward_sum=round(row[1], 4),
                            **dict(zip(fields[first:], map(int, row[2+first:]))))
    return result


def run(args):
    n = 0 if args.evaluate else args.count - args.count // 8
    net = make_policy(args)
    offset = total = 0
    if args.checkpoint:
        extra = load_policy(net, args.checkpoint)
        offset, total = extra["iteration"], extra["train_steps"]
    if args.bridge:
        from bridge_env import BridgeTask
        if args.lifts:
            from steady_env import SteadyTask
            env = SteadyTask(args.count, args.device, n, args.threads, args.lifts)
        else:
            env = BridgeTask(args.count, args.device, n, args.threads)
        bridge_start = extra.get("bridge_start", offset)
        if "bridge_start" not in extra:
            # Smaller independent arm perturbations around a fragile contact.
            # The grippers keep their full exploratory range.
            with torch.no_grad():
                net.log_std.view(2, 8)[:, :7].clamp_(max=math.log(.25))
            for group in net.optimizer.param_groups:
                group["lr"] = .00016
    else:
        env = LineTask(args.count, args.device, n, args.threads)
    args.out.mkdir(exist_ok=False, parents=True)
    (args.out / "pid").write_text(str(os.getpid()) + "\n")
    cfg = dict(task=VERSION, engine="mujoco", seed=args.seed, training=n, probe=args.count-n,
               dimensions=dict(joints=16, velocity=16, servo_error=16, previous=16,
                               projections=24, actions=16),
               period_s=env.period, horizon=args.horizon, iterations=args.iterations,
               device=args.device, threads=args.threads, evaluate=args.evaluate,
               checkpoint=str(args.checkpoint) if args.checkpoint else None)
    if args.bridge:
        cfg.update(bridge_start=bridge_start, curriculum="handoff-v2")
    if args.lifts:
        cfg.update(curriculum="steady-v1", lifts=str(args.lifts))
    (args.out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    print("CONVEYOR", cfg, flush=True)
    if n and not args.checkpoint:
        net.save(args.out / "initial.pt", dict(**cfg, iteration=0, train_steps=0))
    init = [x.detach().clone() for x in net.actor.parameters()]

    def level(k):
        if args.bridge:
            env.span = min(1., .04 + max(0, k - bridge_start - 30) / 500.)
            return 1.
        return 1. if args.evaluate else min(1., k / 1100.)

    env.restart(env.row, level(offset))
    obs = env.observe()
    if obs.shape != (args.count, 88) or not torch.isfinite(obs).all():
        raise ValueError("Expected 88 finite observations per environment")
    start = time.monotonic()
    with (args.out / "metrics.jsonl").open("x", buffering=1) as out:
        for k in range(offset+1, offset+args.iterations+1):
            events, batch = [], []
            for _ in range(args.horizon):
                probe_action = net.act(obs[n:], deterministic=True)[0]
                if n:
                    a, lp, value = net.act(obs[:n])
                    action = torch.cat((a, probe_action))
                else:
                    action = probe_action
                reward, term, trunc, stats = env.step(action)
                events.append(stats)
                # Bootstrap a time-limit cutoff from the last physical state,
                # before restarting any of the finished simulation instances.
                next_obs = env.observe()
                if n:
                    batch.append((obs[:n], a, lp, value, reward[:n], term[:n],
                                  trunc[:n], net.value(next_obs[:n])))
                ids = (term | trunc).nonzero().flatten()
                if len(ids):
                    env.restart(ids, level(k))
                    next_obs = env.observe()
                obs = next_obs
            events = torch.stack(events)
            train = summarize(events[:, :n], args.bridge, bool(args.lifts)) if n else {}
            probe = summarize(events[:, n:], steady=bool(args.lifts))["full"]
            info = {}
            if n:
                if probe.get("success") or probe.get("withdrawn"):
                    net.save(args.out / "candidate.pt", dict(**cfg, iteration=k-1, train_steps=total))
                info = net.update(*(torch.stack(seq) for seq in zip(*batch)))
                with torch.no_grad():
                    net.log_std.clamp_(math.log(.10), math.log(.75))
                total += n * args.horizon
            delta = sum((x.detach()-x0).square().sum()
                        for x, x0 in zip(net.actor.parameters(), init)).sqrt()
            record = dict(iteration=k, train_steps=total, elapsed_s=round(time.monotonic()-start, 2),
                          train=train, probe=probe, actor_l2=round(delta.item(), 5),
                          difficulty=round(level(k), 5), **info)
            if args.bridge:
                record["bridge_span"] = round(env.span, 4)
            line = json.dumps(record, allow_nan=False)
            out.write(line + "\n")
            print("ITER", line, flush=True)
            stop = k == offset+args.iterations or (args.out / "STOP").exists()
            if n:
                extra = dict(**cfg, iteration=k, train_steps=total)
                if k == 1 or k % 10 == 0 or stop:
                    net.save(args.out / "latest.pt", extra)
                if k % 100 == 0 or stop:
                    net.save(args.out / f"iter_{k:05d}.pt", extra)
            if stop:
                break
    (args.out / "finished.json").write_text(line + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    runtime_options(parser, count=1024, seed=27260)
    parser.add_argument("--iterations", type=int, default=1500)
    parser.add_argument("--horizon", type=int, default=48)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--lifts", type=Path, help="PPO post-lift state bank for the handoff-only variant")
    parser.add_argument("--bridge", action="store_true",
                        help="Fine-tune handoff skills; keep standard eval.py for reporting")
    parser.add_argument("--evaluate", action="store_true", help="Run rollouts without updating weights")
    args = parser.parse_args()
    if args.count < 8 or args.horizon < 2 or args.iterations < 1 or args.threads < 1:
        parser.error("Require count >= 8, horizon >= 2, iterations >= 1 and threads >= 1")
    if args.evaluate and not args.checkpoint:
        parser.error("--evaluate requires --checkpoint")
    if args.bridge and (not args.checkpoint or args.evaluate):
        parser.error("--bridge requires a checkpoint and is only for training")
    if args.lifts and not args.bridge:
        parser.error("--lifts requires --bridge")
    run(args)


if __name__ == "__main__":
    main()
