"""Fixed-seed, expert-free validation and sealed final comparison.

Run as python test_policy.py /path/to/{sorter,drawer,balance}. Only complete
validation batches enter the ranking. Never use final trials to select a model.
"""
import argparse
from collections import Counter
import fcntl
import json
import multiprocessing as mp
import os
from pathlib import Path
import time

import numpy as np

VALID = range(910000, 910032)
TEST = range(950000, 950100)
N_STAGES = {'sorter': 5, 'drawer': 4, 'balance': 5}


def worker(name):
    import joint
    joint.torch.set_num_threads(1)
    global task, player, active
    task = joint.environment(name)
    player = active = None


def encode(x):
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(type(x).__name__)


def episode(job):
    import joint
    global player, active
    ck, digest, seed = job
    if active != (ck, digest):
        if joint.digest(ck) != digest:
            raise ValueError(f'Checkpoint changed during evaluation: {ck}')
        player = joint.Player(ck)
        assert player.meta['task'] == ck.parent.name
        active = ck, digest
    x = task.reset(seed)
    m, d = task.m, task.d
    obs, actions, rewards, infos = [x.copy()], [], [], []
    states = []
    depth = 0.

    def snapshot():
        states.append((d.qpos.copy(), d.qvel.copy(), d.mocap_pos.copy(), d.mocap_quat.copy()))

    snapshot()
    controls = []
    for _ in range(task.horizon):
        a = player(x)
        x, reward, done, info = task.step(a)
        obs.append(x.copy())
        actions.append(a.copy())
        rewards.append(float(reward))
        infos.append(info)
        controls.append(d.ctrl.copy())
        snapshot()
        if d.ncon:
            depth = max(depth, -1000 * float(d.contact.dist.min()))
        if done:
            break
    if not done:
        raise RuntimeError('Missing terminal flag')
    levels = np.asarray([r['stage'] for r in infos], dtype=int)
    first = {str(int(k)): int(np.argmax(levels >= k)) + 1 for k in range(1, int(levels.max()) + 1)}
    row = dict(seed=seed, steps=len(actions), success=bool(info['success']),
               stage=int(levels.max()), first_reached=first, return_sum=float(sum(rewards)),
               peak_N=float(max(r.get('peak_N', 0.) for r in infos)),
               depth_mm=max(depth, float(info.get('depth_mm', info.get('penetration_mm', 0.)))),
               terminal=info)
    # N action rows and N+1 states, including the exact reset and terminal states.
    trace = dict(zip(('qpos', 'qvel', 'mocap', 'mocap_quat'), map(np.stack, zip(*states)), strict=True))
    trace.update(obs=np.stack(obs), actions=np.stack(actions), controls=np.stack(controls),
                 rewards=np.asarray(rewards), stages=levels, dt=float(task.dt), seed=seed,
                 success=row['success'], checkpoint=ck.name, sha256=digest,
                 updates=int(player.meta['updates']), physics_dt=float(m.opt.timestep))
    if not all(np.isfinite(v).all() for v in trace.values() if not isinstance(v, str)):
        raise FloatingPointError((ck.name, seed))
    np.testing.assert_allclose(trace['obs'][1:, -task.dim:], trace['actions'], atol=1e-6, rtol=0.)
    trace['info'] = json.dumps(infos, default=encode, allow_nan=False)
    return json.loads(json.dumps(row, default=encode, allow_nan=False)), trace


def save_trace(path, trace):
    tmp = path.with_suffix('.part')
    with tmp.open('wb') as f:
        np.savez_compressed(f, **trace)
    tmp.replace(path)


def stop(run):
    if (run / 'STOP').exists():
        raise InterruptedError('STOP')


def evaluate(pool, ck, dest, seeds):
    import joint
    import mujoco
    run = ck.parent
    dest.mkdir(parents=True, exist_ok=True)
    digest = joint.digest(ck)
    summary = dest / 'summary.json'
    if summary.exists():
        row = json.loads(summary.read_text())
        if (row['sha256'], row['first_seed'], row['total']) != (digest, seeds.start, len(seeds)):
            raise RuntimeError(f'Existing result belongs to another protocol: {dest}')
        return row
    trials, traces = [], []
    jobs = [(ck, digest, seed) for seed in seeds]
    for row, trace in pool.imap(episode, jobs, chunksize=1):
        stop(run)
        trials.append(row)
        traces.append(trace)
        if seeds == TEST:
            save_trace(dest / f"{row['seed']}.npz", trace)
    stop(run)
    assert [r['seed'] for r in trials] == list(seeds)
    updates = 0 if ck.stem == 'bc' else int(ck.stem.split('_')[1])
    assert all(t['updates'] == updates for t in traces)
    returns = np.asarray([r['return_sum'] for r in trials])
    sample = int(np.argmin(np.abs(returns - np.median(returns))))
    save_trace(dest / 'sample.npz', traces[sample])
    success = sum(r['success'] for r in trials)
    result = dict(task=run.name, checkpoint=ck.name, sha256=digest, updates=updates,
                  first_seed=seeds.start, total=len(trials), success=success,
                  rate=success / len(trials), mean_return=float(returns.mean()),
                  mean_steps=float(np.mean([r['steps'] for r in trials])),
                  reached=[sum(r['stage'] >= k for r in trials) for k in range(1, N_STAGES[run.name]+1)],
                  stages=dict(Counter(str(r['stage']) for r in trials)),
                  peak_N=max(r['peak_N'] for r in trials), depth_mm=max(r['depth_mm'] for r in trials),
                  sample_seed=trials[sample]['seed'], sample_success=trials[sample]['success'],
                  sample_rule='nearest median return, then lowest seed',
                  human=False, expert=False, exploration=False, mujoco=mujoco.__version__,
                  stamp=time.time())
    joint.write(dest / 'trials.json', trials)
    joint.write(summary, result)
    return result


def watch(run, pool):
    import joint
    out = run / 'eval'
    index = out / 'results.jsonl'
    rows = {}
    if index.exists():
        for line in index.read_text().splitlines():
            r = json.loads(line)
            rows[r['checkpoint']] = r
    while True:
        stop(run)
        # Read completion before listing files so the last publish cannot be missed.
        finished = (run / 'finished.json').is_file()
        base = run / 'bc.pt'
        if not base.is_file():
            if finished:
                raise FileNotFoundError(base)
            time.sleep(1)
            continue
        snapshots = sorted(run.glob('actor_[0-9][0-9][0-9][0-9][0-9][0-9].pt'))
        for ck in [base, *snapshots]:
            stop(run)
            if ck.name in rows:
                continue
            result = evaluate(pool, ck, out / ck.stem, VALID)
            joint.log(index, result)
            rows[ck.name] = result
            joint.write(out / 'latest.json', result)
            print('Validation', result, flush=True)
        if finished:
            break
        time.sleep(1)

    # Lock validation-only selection before any holdout episodes are evaluated.
    steps = [int(p.stem.split('_')[1]) for p in snapshots]
    if steps != list(range(2500, 200001, 2500)):
        raise RuntimeError(f'Incomplete training series ({len(steps)} snapshots). Holdout remains closed.')
    sac = [rows[p.name] for p in snapshots]
    best = max(sac, key=lambda r: (r['success'], r['mean_return'], -r['updates']))
    chosen = dict(bc=rows['bc.pt'], best=best, last=sac[-1])
    final = run / 'final'
    final.mkdir(exist_ok=True)
    selection = dict(rule='validation success, mean return, earliest checkpoint', validation=chosen)
    manifest = final / 'selection.json'
    if manifest.exists() and json.loads(manifest.read_text()) != selection:
        raise RuntimeError('Holdout selection is already fixed')
    joint.write(manifest, selection)
    comparison = {}
    for label, val in chosen.items():
        stop(run)
        ck = run / val['checkpoint']
        if joint.digest(ck) != val['sha256']:
            raise RuntimeError(f'Changed checkpoint: {ck}')
        comparison[label] = evaluate(pool, ck, final / label, TEST)
        print('Holdout', label, comparison[label], flush=True)
    joint.write(final / 'comparison.json', comparison)


def main():
    import joint
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    root = args.run.resolve()
    if root.name not in joint.TASKS or args.workers < 1:
        parser.error('Use a task directory and a positive worker count')
    (root / 'eval').mkdir(exist_ok=True, parents=True)
    joint.torch.set_num_threads(1)
    with (root / 'eval' / 'worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with mp.get_context('fork').Pool(args.workers, worker, (root.name,)) as pool:
            try:
                watch(root, pool)
            except InterruptedError:
                print('Stopped, completed validation batches retained.', flush=True)


if __name__ == '__main__':
    main()
