"""On-policy PPO from scratch or following a simulation demonstration warm start."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from . import REACH, LIFT, DRAWER
from .learning import Agent, imitate, read_expert


def advantages(reward, value, next_value, terminal, timeout, gamma=.99, lam=.95):
    """Bootstrap the final frame of a timeout. Never bootstrap a terminal failure or success."""
    delta = reward + gamma * next_value.masked_fill(terminal, 0.) - value
    gae = torch.empty_like(delta)
    carry = torch.zeros_like(delta[0])
    for t in reversed(range(len(delta))):
        carry = delta[t] + gamma * lam * carry * ~(terminal[t] | timeout[t])
        gae[t] = carry
    return gae


def _transition(env, action):
    nxt, reward, terminal, timeout, info = env.step(action)
    end = terminal or timeout
    current = env.reset()[0] if end else nxt
    return nxt, reward, terminal, timeout, current, info["is_success"]


@torch.no_grad()
def rollout(agent, envs, current, horizon, pool):
    device = agent.center.device
    batches = []
    for _ in range(horizon):
        x = torch.as_tensor(current, device=device)
        mean = agent.mean(x)
        raw = mean + agent.log_std.exp() * torch.randn_like(mean)
        states = list(pool.map(_transition, envs, raw.tanh().cpu().numpy()))
        nxt, reward, term, timeout, current, success = map(np.asarray, zip(*states))
        batches.append((x, raw, agent.log_prob(mean, raw), agent.value(x),
                        agent.value(torch.as_tensor(nxt, device=device)),
                        torch.as_tensor(reward, device=device, dtype=torch.float32),
                        torch.as_tensor(term, device=device), torch.as_tensor(timeout, device=device),
                        torch.as_tensor(success, device=device)))
    return current, tuple(torch.stack(col) for col in zip(*batches))


def update(agent, batch, optimizer, expert):
    x, raw, old_logp, v, vn, reward, term, timeout, success = batch
    gae = advantages(reward, v, vn, term, timeout)
    returns = (gae + v).flatten()
    adv = ((gae - gae.mean()) / gae.std(unbiased=False).clamp_min(1e-6)).flatten()
    x, raw, old_logp = x.flatten(0, 1), raw.flatten(0, 1), old_logp.flatten()
    before = torch.nn.utils.parameters_to_vector(agent.actor.parameters()).detach().clone()
    metrics = []
    for _ in range(4):
        for idx in torch.randperm(len(x), device=x.device).split(128):
            log_ratio = agent.log_prob(agent.mean(x[idx]), raw[idx]) - old_logp[idx]
            ratio = log_ratio.exp()
            policy = -torch.minimum(ratio * adv[idx], ratio.clamp(.8, 1.2) * adv[idx]).mean()
            value = (agent.value(x[idx]) - returns[idx]).square().mean()
            demo = x.new_zeros(())
            if expert is not None:
                inputs, labels = expert
                take = torch.randint(len(inputs), (128,), device=x.device)
                demo = (agent.mean(inputs[take]).tanh() - labels[take]).square().mean()
            # Real sampled actions above determine PPO ratios. Demonstrations form a separate loss.
            loss = policy + .5 * value + 2. * demo
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.actor.parameters(), 1., error_if_nonfinite=True)
            torch.nn.utils.clip_grad_norm_(agent.critic.parameters(), 5., error_if_nonfinite=True)
            torch.nn.utils.clip_grad_norm_([agent.log_std], .5, error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                agent.log_std.clamp_(-4.6, -.4)
                metrics.append(torch.stack((policy, value, demo, (ratio - 1. - log_ratio).mean())))
    avg = torch.stack(metrics).mean(0).tolist()
    after = torch.nn.utils.parameters_to_vector(agent.actor.parameters()).detach()
    return dict(zip(("policy_loss", "value_loss", "demo_loss", "approx_kl"), avg),
                actor_change=float((after - before).norm()), mean_reward=float(reward.mean()),
                episodes=int((term | timeout).sum()), successes=int(success.sum()))


def train(args):
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Choose an empty output directory: {out}")
    out.mkdir(parents=True, exist_ok=True)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    demo_file = args.dataset
    if not demo_file and args.demos:
        from .collect import collect
        demo_file = out / "demos.npz"
        collect(args.task, args.demos, args.demo_seed,
                args.noise if args.noise is not None else {REACH: .055, LIFT: .02, DRAWER: 0.}[args.task],
                demo_file)
    envs = []
    try:
        for _ in range(args.num_envs):
            envs.append(gym.make(args.task).unwrapped)
        first = envs[0]
        dims = (first.observation_space.shape[0], first.action_space.shape[0])
        std = {REACH: .055, LIFT: .02, DRAWER: .015}[args.task] if demo_file else .4
        agent = Agent(args.task, *dims, std=std).to(args.device)
        expert = None
        setup = {k: v for k, v in vars(args).items() if k not in ("dataset", "out")}
        setup.update(dimensions=dims, initial_std=std, external_data=bool(args.dataset),
                     torch=str(torch.__version__), gymnasium=gym.__version__)
        if not args.lr:
            args.lr = (1.5e-6 if args.task == DRAWER else 2.e-5) if demo_file else 3.e-4
        setup["lr"] = args.lr
        if demo_file:
            with np.load(demo_file, allow_pickle=False) as demos:
                setup.update(demos=int(demos["end"].sum()), demo_seed=int(demos["seed"]),
                             noise=float(demos["noise"]))
            expert = read_expert(demo_file, agent)
            setup["bc_mse"] = imitate(agent, expert, args.bc_steps)
            agent.save(out / "bc.pt", "bc", 0)
            print(f"BC {args.bc_steps} updates, MSE {setup['bc_mse']:.6g}", flush=True)
        else:
            agent.save(out / "initial.pt", "random", 0)
        (out / "config.json").write_text(json.dumps(setup, indent=2) + "\n")
        optimizer = torch.optim.Adam([
            {"params": agent.actor.parameters(), "lr": args.lr},
            {"params": [agent.log_std], "lr": .00025},
            {"params": agent.critic.parameters(), "lr": .001}], eps=1e-5)
        current = np.stack([e.reset(seed=100000 + args.seed + i)[0] for i, e in enumerate(envs)])
        with ThreadPoolExecutor(max_workers=len(envs)) as pool, (out / "metrics.jsonl").open("w") as log:
            for iteration in range(1, args.iterations + 1):
                current, batch = rollout(agent, envs, current, args.horizon, pool)
                steps = iteration * len(envs) * args.horizon
                stats = update(agent, batch, optimizer, expert)
                line = json.dumps(dict(iteration=iteration, steps=steps, **stats), allow_nan=False)
                print(line, file=log, flush=True)
                print(line, flush=True)
                stage = "bc+ppo" if expert else "ppo"
                agent.save(out / "latest.pt", stage, steps)
                if iteration % args.save_every == 0:
                    agent.save(out / f"iter_{iteration:04d}.pt", stage, steps)
    finally:
        for e in envs:
            e.close()
