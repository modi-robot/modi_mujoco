"""Full moving-belt test. No post-lift resets or trajectory files for scored episodes."""
import argparse
from pathlib import Path
import json
import numpy as np
import torch

from train import LineTask, load_policy, make_policy, runtime_options
from wrist_servo import WristServo
from steady_env import smooth_commands


def motion(q, dt):
    # Same first 1.998 s after lifting. Ignore sign changes in the dead band.
    vel = np.diff(q, axis=0) / dt
    acc = np.diff(vel, axis=0) / dt
    flips = []
    for v in vel.T:
        s = np.sign(v[np.abs(v) > .08])
        flips.append(int(np.sum(np.diff(s) != 0)))
    return dict(j1=flips[0], reversals=sum(flips),
                rms_acc=round(float(np.mean(acc**2)**.5), 5))


@torch.no_grad()
def run(args):
    n = args.count
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    net = make_policy(args)
    meta = load_policy(net, args.weights)
    net.eval()
    filtered = meta.get('curriculum') == 'steady-v1'
    env = LineTask(n, args.device, 0, args.threads)
    env.restart(env.row, 1.)
    assist = args.assist
    servo = WristServo(env.model, n, alpha=args.alpha, capture=args.capture, hold=args.hold)
    slot = env.slot.numpy().copy()
    speed = env.belt_v[:, 0].numpy().copy()
    start = env.states.copy()
    best = np.zeros(n, dtype=int)
    end = np.zeros_like(best)
    lift = np.zeros_like(best)
    hand = np.zeros_like(best)
    stable = np.zeros_like(best)
    retreat = np.zeros(n)
    initial_gap = np.zeros(n)
    states, control, trace = [], [], []
    for t in range(1, 481):
        obs = env.observe()
        raw = net.act(obs, deterministic=True)[0]
        action = servo.act(obs, raw) if assist else (smooth_commands(raw, env.prev) if filtered else raw)
        _, term, trunc, _ = env.step(action)
        active = end == 0
        stage = env.stage.numpy()
        pad, mount, belt = env.contact_forces()
        gap = (env.targets - env.palms_xyz).norm(dim=2)
        right_only = ((pad[:, 1].amin(1) > .04) & (pad[:, 0].amax(1) < .02) &
                      (env.q[:, 7] < .535) & (gap[:, 1] < .023) &
                      (env.ends()[:, :, 2].amin(1) > .611) & (mount < .03) &
                      (belt < .03)).numpy()
        states.append(env.states.copy())
        control.append(env.cmd.numpy().copy())
        trace.append(np.column_stack((stage, pad.flatten(1), right_only, gap, servo.state)))
        best[active] = np.maximum(best[active], stage[active])
        at_lift = active & (stage >= 2) & (lift == 0)
        lift[at_lift] = t
        initial_gap[at_lift] = gap[at_lift, 1].numpy()
        hand[active & (stage >= 4) & (hand == 0)] = t
        checking = active & (hand > 0) & (t > hand)
        stable[checking & right_only & (stable == t-hand-1)] += 1
        done = (term | trunc).cpu().numpy()
        finish = done | ((hand > 0) & (t >= hand + 84)) | (t == 480)
        retreat[active & finish] = gap[active & finish, 0].numpy()
        end[active & finish] = t
        if end.all():
            break
        # Inactive rows are excluded forever; keep their physics well defined.
        if done.any():
            env.restart(torch.from_numpy(np.flatnonzero(done)), 1.)
    states, control, trace = map(np.stack, (states, control, trace))
    ok = (stable >= 84) & (retreat > .040) & (initial_gap > .18)
    motion_rows = {}
    arm_q = np.r_[1:8, 14:21]
    for i in range(n):
        if lift[i] and end[i] - lift[i] >= 111:
            q = states[lift[i]-1:lift[i]+111, i][:, arm_q]
            motion_rows[str(i)] = motion(q, env.period)
    summary = dict(model=str(args.weights), iteration=meta['iteration'], seed=args.seed,
                   count=n, assist=assist, filtered=filtered,
                   reached=[int((best >= j).sum()) for j in range(1, 5)],
                   retained_half_s=int((stable >= 28).sum()), retained_1_5_s=int((stable >= 84).sum()),
                   verified=int(ok.sum()), successful_ids=np.where(ok)[0].tolist(),
                   handoff_step=hand.tolist(), motion=motion_rows,
                   parameters=dict(alpha=args.alpha, capture=args.capture, hold=args.hold))
    if ok.any():
        passing = np.where(ok)[0]
        i = int(passing[np.argsort(hand[passing], kind="stable")[len(passing)//2]])
    else:
        i = int(np.argmax(best*1000 + stable))
    frames = []
    for k in range(end[i]):
        s = states[k, i]
        m = trace[k, i]
        frames.append(dict(t=round((k+1)*env.period, 5), q=[s[1:27].tolist()],
                           p=[s[28:31].tolist()], r=[s[31:35].tolist()],
                           stage=int(m[0]), forces=m[1:5].tolist(), right_only=bool(m[5]),
                           controller=int(m[8]), gap_mm=np.round(m[6:8]*1000, 2).tolist()))
    sample = dict(engine='mujoco', label='PPO + 腕部视觉伺服' if assist else 'PPO',
                  verified=bool(ok[i]), seed=args.seed, iteration=meta['iteration'], example=i,
                  names=list(env.names), speed=float(speed[i]), slot=slot[i].tolist(), frames=frames)
    summary.update(example=i, lift=int(lift[i]), hand=int(hand[i]), end=int(end[i]),
                   first_gap_mm=round(float(initial_gap[i])*1000, 1),
                   last_gap_mm=round(float(retreat[i])*1000, 1))
    np.savez_compressed(out/'audit.npz', initial=start[i], states=states[:end[i], i],
                        control=control[:end[i], i], slot=slot[i], speed=speed[i], hand=hand[i])
    for key, value in (('sample', sample), ('summary', summary)):
        (out/(key+'.json')).write_text(json.dumps(value, allow_nan=False)+'\n')
    print({k:v for k,v in summary.items() if not isinstance(v, list) or k=='reached' if k!='motion'})


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    runtime_options(p, count=128, seed=40887)
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--assist', action='store_true')
    p.add_argument('--alpha', type=float, default=.76)
    p.add_argument('--capture', type=float, default=.54)
    p.add_argument('--hold', type=float, default=.688)
    run(p.parse_args())
