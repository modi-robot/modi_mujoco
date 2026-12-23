"""Record new simulated demonstrations, with a separate dynamics-only audit.

The teacher exists only in this offline recorder. There is no agent selection
or ranked replay. Every requested ID is assigned a fresh moving-belt reset.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch
from assembly import Assembly, project
from audit_assembly import replay
from fit_assembly import TestBed, save
from train import make_policy, load_policy


def write_npz(path, **data):
    temp = path.with_suffix('.tmp')
    with temp.open('wb') as out:
        np.savez_compressed(out, **data)
    temp.replace(path)


@torch.no_grad()
def record(net, cfg, args, ids, attempt):
    n = len(ids)
    env = TestBed(n, 'cpu', 0, min(args.threads, n))
    env.record_peaks = True
    env.restart(env.row, 1.)
    expert = Assembly(env.model, n, cfg['parameters'])
    start = env.states.copy()
    slots = env.slot.numpy().copy()
    speeds = env.belt_v[:, 0].numpy().copy()
    done_at = np.zeros(n, int)
    end = np.zeros(n, int)
    failed = np.zeros(n, bool)
    history = []
    obs, pixels = env.observe(), project(env)
    for t in range(1, 821):
        raw = net.act(obs, deterministic=True)[0]
        action = expert.control(obs, raw, pixels).clamp(-1., 1.)
        reward, terminal, truncated, _ = env.step(action)
        nxt, next_pixels = env.observe(), project(env)
        pad, fixture, belt = env.contact_forces()
        stage = env.stage.numpy()
        history.append(dict(
            obs=obs.numpy(), action=action.numpy(), reward=reward.numpy(),
            next_obs=nxt.numpy(), done=terminal.numpy(), stage=stage.copy(),
            forces=pad.flatten(1).numpy(), pixels=pixels, next_pixels=next_pixels,
            peak_N=env.peaks.copy(), fixture_N=fixture.numpy(), belt_N=belt.numpy(),
            states=env.states.copy(), control=env.cmd.numpy().copy()))
        obs, pixels = nxt, next_pixels
        active = end == 0
        done_at[active & (stage == 7) & (done_at == 0)] = t
        bad = ((terminal | truncated).numpy() & (done_at == 0))
        delta = (env.ends() - env.slot[:, None] - env.inserts).numpy()
        xy = np.linalg.norm(delta[:, :, :2], axis=-1).max(1)
        z = np.abs(delta[:, :, 2]).max(1)
        bad |= ((stage >= 4) & (pad[:, 0].amax(1).numpy() > .02))
        bad |= ((stage == 7) & ((pad.amax((1, 2)).numpy() > .02) |
                              (fixture.numpy() < .08) | (xy >= .0048) | (z >= .0015)))
        failed |= active & bad
        end[active & (failed | ((done_at > 0) & (t >= done_at+70)) | (t == 820))] = t
        if end.all():
            break
    meta = []
    for j, idx in enumerate(ids):
        k, length = int(done_at[j]), int(end[j])
        tag = f'episode_{idx:03d}'
        item = dict(id=idx, attempt=attempt, row=j, batch=n, steps=k, speed=float(speeds[j]),
                    slot=slots[j].tolist(), start=start[j, 28:31].tolist(),
                    last_stage=int(history[length-1]['stage'][j]))
        ok = bool(not failed[j] and k > 0 and length == k+70)
        item['success'] = ok
        meta.append(item)
        if not ok:
            continue
        arrays = {key: np.stack([row[key][j] for row in history[:length]]) for key in history[0]}
        audit = args.out/'audit'/tag
        audit.mkdir(parents=True, exist_ok=False)
        stages = arrays['stage']
        milestones = [int(np.flatnonzero(stages == i)[0] + 1) for i in range(1, 8)]
        write_npz(audit/'audit.npz', initial=start[j], states=arrays.pop('states'),
                  control=arrays.pop('control'), stages=stages, hand=milestones[3],
                  slot=slots[j], speed=speeds[j])
        demo = {key: arr[:k] for key, arr in arrays.items()}
        assert demo['obs'].shape == (k, 88) and demo['action'].shape == (k, 16)
        assert demo['pixels'].shape == (k, 26, 2)
        assert demo['done'].sum() == 1 and demo['done'][-1]
        np.testing.assert_array_equal(demo['obs'][1:], demo['next_obs'][:-1])
        np.testing.assert_array_equal(demo['next_obs'][:, 48:64], demo['action'])
        np.testing.assert_array_equal(demo['pixels'][1:], demo['next_pixels'][:-1])
        write_npz(args.out/(tag+'.npz'), **demo)
        item.update(milestones=milestones, duration_s=round(k*env.period, 5),
                    peak_N=demo['peak_N'].max(0).round(4).tolist(),
                    reward_sum=float(demo['reward'].sum()))
    return meta


def check(path):
    with np.load(path/'audit.npz', allow_pickle=False) as src:
        report = replay(src)
    save(path/'contacts.json', report)
    ok = (report['stage_mismatches'] == 0 and report['hand_step_matches']
          and report['max_state_error'] < 1.e-6 and report['post_success_s'] >= 1.259
          and report['arm_to_arm_contacts'] == 0 and report['left_recontacts'] == 0
          and report['post_success_recontact_steps'] == 0 and report['post_success_unseated_steps'] == 0
          and report['post_success_no_floor_steps'] == 0 and report['post_success_moving_steps'] == 0
          and report['final']['seated'] and report['final']['floor_contact'])
    return dict(passed=bool(ok), xy_mm=report['final']['xy_mm'],
                max_state_error=report['max_state_error'], physics_steps=report['physics_steps'],
                left_recontacts=report['left_recontacts'], arm_contacts=report['arm_to_arm_contacts'],
                unseated_steps=report['post_success_unseated_steps'],
                rms_acc=report['motion_all']['rms_acc_rad_s2'],
                max_overlap_mm=report['max_overlap_mm'], other_contacts=report['non_board_contacts'])


def main(args):
    args.out.mkdir(exist_ok=True, parents=True)
    if list(args.out.glob('episode_*.npz')):
        raise FileExistsError('Choose a new output directory')
    net = make_policy(args)
    policy = load_policy(net, args.weights)
    net.eval()
    cfg = json.loads(args.config.read_text())
    ids = list(range(20))
    manifest = dict(type='offline_simulator_expert', seed=args.seed, requested=20,
                    weights=str(args.weights), controller=str(args.config), expert_config=cfg,
                    ppo_iteration=policy['iteration'], control_period_s=.018, physics_period_s=.001,
                    attempts=[], status='recording', pixels_invalid='NaN')
    for attempt in range(1, 5):
        rows = record(net, cfg, args, ids, attempt)
        manifest['attempts'].extend(rows)
        ids = [r['id'] for r in rows if not r['success']]
        print('round', attempt, 'outstanding', ids, flush=True)
        save(args.out/'manifest.json', manifest)
        if not ids:
            break
    if ids:
        raise RuntimeError(f'Failed to record IDs {ids}')
    episodes = sorted([r for r in manifest['attempts'] if r['success']], key=lambda r:r['id'])
    manifest.update(total_steps=sum(r['steps'] for r in episodes), episodes=episodes,
                    status='recorded', count=len(episodes), retries=len(manifest['attempts'])-20)
    save(args.out/'manifest.json', manifest)
    print('recorded', manifest['total_steps'], 'steps', flush=True)
    paths = [args.out/'audit'/f"episode_{r['id']:03d}" for r in episodes]
    with ProcessPoolExecutor(max_workers=args.threads) as pool:
        for item, result in zip(episodes, pool.map(check, paths)):
            item['audit'] = result
            print(item['id'], result, flush=True)
    manifest['passed'] = sum(r['audit']['passed'] for r in episodes)
    manifest['status'] = 'verified' if manifest['passed'] == 20 else 'inspection_required'
    save(args.out/'manifest.json', manifest)
    print(manifest['status'], manifest['passed'], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, default=Path('var/mjline/experts20'))
    p.add_argument('--weights', type=Path, default=Path('var/mjline/bridge02/iter_01000.pt'))
    p.add_argument('--config', type=Path, default=Path('var/mjline/assembly03/model.json'))
    p.add_argument('--seed', type=int, default=9185203)
    p.add_argument('--threads', type=int, default=5)
    p.set_defaults(device='cpu')
    main(p.parse_args())
