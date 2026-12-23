"""独立录制连续 20 组全程示范，逐项回读 LeRobot 数据，随机初始化行为克隆。"""
import argparse
import json
from pathlib import Path
import torch
import numpy as np
from collect import collect, export
from learn import demonstrations
from joint import TASKS, Player, policy, mean, save, norm, write, log, sources, digest


def prepare(out, name, seed, bc_steps):
    if not (out / 'demo.json').is_file():
        out.mkdir(exist_ok=True, parents=True)
        write(out / 'source.json', sources(name))
        collect('j_' + name, out, 81140)
    assert sources(name) == json.loads((out / 'source.json').read_text())
    if not json.loads((out / 'demo.json').read_text()).get('verified'):
        export(out)
    task, data = demonstrations(out)
    assert task == 'j_' + name
    x, a, y, r, done = data
    nu = a.shape[1]
    assert nu == (8 if name == 'drawer' else 16)
    np.testing.assert_allclose(y[:, -nu:], a, atol=1e-6)
    assert all(np.isfinite(c).all() for c in data)
    if (out / 'bc.pt').is_file():
        return
    torch.manual_seed(seed)
    net = policy(x.shape[1], nu, 'cuda:0')
    scale = np.maximum(x.std(0), .095)
    scale[-nu:] = np.maximum(scale[-nu:], 1.5 if name == 'balance' else .28)
    meta = dict(task=name, updates=0, steps=0, human_steps=0, seed=seed,
                source=sources(name), center=torch.from_numpy(x.mean(0)), dim=nu,
                scale=torch.from_numpy(scale), demo_sha256=digest(out / 'demo.json'),
                bc_steps=bc_steps)
    save(out / 'random.pt', dict(meta, actor=net.actor.state_dict(), bc_steps=0))
    if name == 'drawer':
        from warmstart_drawer import bootstrap
        # 初始参数仍只来自本次随机初始化，未来命令仅用于离线监督。
        fresh = Player(out / 'random.pt')
        net = bootstrap(out, fresh.net.train(), meta, steps=4400)
        save(out / 'bc.pt', dict(meta, actor=net.actor.state_dict(), bc_steps=4400,
                                joint_horizon=10, bc_seed=1))
        return
    obs = torch.from_numpy(norm(x, meta)).cuda()
    target = torch.from_numpy(a).cuda()
    opt = torch.optim.Adam(net.get_optim_params()['actor'], lr=.0008)
    print('BC from random initialization', name, x.shape, a.shape, flush=True)
    for step in range(1, bc_steps+1):
        if step in (bc_steps//2, 4*bc_steps//5):
            for group in opt.param_groups:
                group['lr'] *= .28
        ids = torch.randint(len(x), (256,), device='cuda')
        u = obs[ids].clone()
        u[:, :-nu] += .008*torch.randn_like(u[:, :-nu])
        u[:, -nu:] += .065*torch.randn_like(u[:, -nu:])
        err = mean(net, u) - target[ids]
        loss = err.square().mean() + .16*err[:, 7::8].square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 250 == 0 or step == bc_steps:
            row = dict(bc_step=step, loss=float(loss.detach()))
            log(out / 'bc.jsonl', row)
            print(row, flush=True)
    save(out / 'bc.pt', dict(meta, actor=net.actor.state_dict()))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('name', choices=TASKS)
    p.add_argument('out', type=Path)
    p.add_argument('--seed', type=int, default=34492)
    p.add_argument('--bc', type=int, default=6000)
    args = p.parse_args()
    prepare(args.out.resolve(), args.name, args.seed, args.bc)
