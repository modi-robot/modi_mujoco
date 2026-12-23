"""LeRobot drawer warm start from exactly the recorded twenty demonstrations.

Offline supervision only. The original actuator limits, physics, reward,
critic transitions and final policy architecture are untouched.
"""
from pathlib import Path
import numpy as np
import torch
from torch import nn
import joint

RATE_DT = np.array([.016] * 7 + [.028], np.float32)


def feature(obs):
    # Reconstruct the eight measurable motor commands. Combine with the
    # projected handle marker pixels. Do not use reward, stage, or time.
    ctrl = obs[..., :8] + obs[..., 16:24] * .10
    return np.concatenate((ctrl, obs[..., 24:26], obs[..., 27:29]), axis=-1)


def samples(folder, horizon=10):
    paths = sorted((Path(folder) / 'demonstrations').glob('*.npz'))
    assert len(paths) == 20
    inputs, targets = [], []
    for path in paths:
        with np.load(path, allow_pickle=False) as record:
            assert record['done'][-1] and record['done'].sum() == 1
            x = feature(record['obs'])
            nxt = feature(record['next_obs'])
            idx = np.minimum(np.arange(len(x)) + horizon - 1, len(x) - 1)
            inputs.append(x)
            targets.append((nxt[idx, :8] - x[:, :8]) / (horizon * RATE_DT))
    return np.concatenate(inputs), np.concatenate(targets)


def bootstrap(folder, net, meta, steps=4400):
    """Call on the fresh LeRobot actor on CPU before constructing SAC."""
    assert next(net.parameters()).device.type == 'cpu'
    torch.set_num_threads(1)
    torch.manual_seed(1)
    x, y = samples(folder)
    center, scale = x.mean(0), np.maximum(x.std(0), .035)
    features = torch.tensor((x - center) / scale)
    target = torch.tensor(y)
    correction = torch.tensor(scale[:8] / (RATE_DT * 10))
    spread = torch.tensor([.003] * 8 + [.0007] * 4) / torch.tensor(scale)
    layer = net.actor.encoder.state_encoder[0]
    assert layer.in_features == 38 and layer.out_features == 256
    net.actor.encoder.state_encoder[0] = nn.Linear(12, layer.out_features)
    opt = torch.optim.Adam(net.get_optim_params()['actor'], lr=.0007)
    for i in range(steps):
        ids = torch.randint(len(features), (128,))
        delta = spread * torch.randn(len(ids), 12)
        b = features[ids] + delta
        # Keep the future command fixed when the measured command deviates.
        out = joint.mean(net, b)
        loss = (out - target[ids] + delta[:, :8] * correction).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i in (steps // 2, steps * 4 // 5):
            opt.param_groups[0]['lr'] *= .24
    print('drawer BC loss', loss.item(), flush=True)
    # Fuse the affine 38 -> 12 feature map into the 38-input network.
    # LeRobot deployment, online training and manual intervention stay unchanged.
    original_center = meta['center'].cpu().numpy()
    original_scale = meta['scale'].cpu().numpy()
    slope = torch.tensor(feature(np.diag(original_scale)) / scale)
    bias = torch.tensor((feature(original_center) - center) / scale)
    with torch.no_grad():
        small = net.actor.encoder.state_encoder[0]
        layer.weight.copy_(small.weight @ slope.T)
        layer.bias.copy_(small(bias))
        net.actor.encoder.state_encoder[0] = layer
    return net
