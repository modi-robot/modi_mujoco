"""复核真实优化器步数及控制日志。读取快照，不启动专家，不改变环境、权重与评测记录。"""
import argparse
from pathlib import Path
import json
import numpy as np
import torch
import mujoco as mj
from joint import TASKS, Player, digest, environment, write


def load(p):
    return torch.load(p, map_location='cpu', weights_only=True)


def check(out, which):
    train = load(out/'train.pt')
    bc = load(out/'bc.pt')
    demo = json.loads((out/'demo.json').read_text())
    assert demo['successes'] == demo['attempts'] == 20 and demo['verified']
    assert train['bc'] == digest(out/'bc.pt') and bc['demo_sha256'] == digest(out/'demo.json')
    updates = train['updates']
    counts = {}
    for key, group in train['optimizers'].items():
        steps = {int(opt['step']) for opt in group['state'].values()}
        assert steps == {updates}
        counts[key] = steps.pop()
    assert set(counts) == {'actor', 'critic', 'temperature'}
    for prefix in ('critic_ensemble', 'critic_target'):
        for q in (0, 1):
            assert any(k.startswith(f'{prefix}.critics.{q}.') for k in train['sac'])
    assert all(torch.isfinite(v).all() for group in ('policy','sac') for v in train[group].values())
    folder = out/'eval'
    if which:
        folder = out/'final'/which
        score = json.loads((folder/'summary.json').read_text())
    else:
        score = json.loads((folder/'latest.json').read_text())
        folder = folder/Path(score['checkpoint']).stem
    path = out/score['checkpoint']
    assert digest(path) == score['sha256']
    policy = Player(path)
    task = environment(out.name)
    # 对同一开局重新积分，不写入轨迹中的任何关节姿态。
    with np.load(folder/'sample.npz', allow_pickle=False) as z:
        x = task.reset(int(z['seed']))
        aerr = qerr = rerr = 0.
        frames = len(z['actions'])
        for j, (a, q, reward) in enumerate(zip(z['actions'], z['qpos'][1:], z['rewards'], strict=True)):
            action = policy(x)
            x, r, done, info = task.step(action)
            aerr = max(aerr, float(np.max(abs(action-a))))
            qerr = max(qerr, float(np.max(abs(task.d.qpos-q))))
            rerr = max(rerr, abs(r-reward))
            assert done == (j == frames-1)
        assert bool(info['success']) == bool(z['success'])
        assert max(aerr,qerr,rerr) < 1.e-6
    params = load(path)['actor']
    delta = sum(float((v-bc['actor'][k]).double().square().sum()) for k,v in params.items())**.5
    if score['updates']:
        assert delta > 0.
    return dict(task=out.name, demo_frames=demo['frames'], actions=task.dim,
                observation=len(x), steps_by_optimizer=counts,
                checkpoint=score['checkpoint'], checkpoint_sha256=score['sha256'],
                actor_l2_change_from_bc=delta, success=score['success'], total=score['total'],
                teacher_at_inference=False, sample_seed=score['sample_seed'], physics_steps=round(frames*task.dt/task.m.opt.timestep),
                sample_success=score['sample_success'], max_action_error=aerr, max_state_error=qerr,
                max_reward_error=float(rerr), mujoco=mj.__version__)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('runs', type=Path)
    p.add_argument('--final', choices=['best','last','bc'])
    args = p.parse_args()
    torch.set_num_threads(1)
    report = {name:check(args.runs/name, args.final) for name in TASKS}
    print(json.dumps(report, ensure_ascii=False, indent=2))
    write(args.runs / ('audit-' + (args.final or 'progress') + '.json'), report)
