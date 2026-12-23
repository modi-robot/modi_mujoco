"""PPO training from observed post-lift states, plus an online command filter."""
import numpy as np
import torch

from bridge_env import BridgeTask
from env import rotate


def smooth_commands(raw, previous):
    # Applied during simulation, never to logged joint positions or video.
    rate = torch.tensor([.44] * 7 + [.74]).repeat(2)
    change = torch.tensor([.265] * 7 + [.55]).repeat(2)
    return previous + ((raw.cpu() - previous) * rate).clamp(-change, change)


class SteadyTask(BridgeTask):
    def __init__(self, n, device, training, threads, bank):
        super().__init__(n, device, training, threads)
        with np.load(bank, allow_pickle=False) as f:
            self.lifts = f["frames"]
        assert self.lifts.shape[1] == self.states.shape[1] + 95
        self.released = torch.zeros(n, dtype=torch.bool)
        self.retreat = torch.zeros(n)
        self.quality = torch.zeros(n)
        self.drives = torch.tensor([0., 1., 0.]).expand(n, 3)
        self.normal = torch.tensor([1., 0., 0.]).expand(n, 3)
        self.arm_cols = [*range(7), *range(8, 15)]
        pattern = torch.tensor([0, 0, 0, 2, 2, 5, 5, 5])
        self.mode[:training] = pattern[self.row[:training] % len(pattern)]

    def restart(self, ids, level):
        ids = ids.cpu()
        roll = ids[self.mode[ids] == 5]
        self.mode[roll] = 2
        super().restart(ids, level)
        self.mode[roll] = 5
        self.released[ids] = False
        self.retreat[ids] = self.quality[ids] = 0
        ordinary = ids[self.mode[ids] == 2]
        opening = ordinary[torch.rand(len(ordinary)) < .5]
        if len(opening):
            q = .09 * torch.rand(len(opening))
            self.cmd[opening, 15] = q
            self.states[opening.numpy(), 21:27] = q[:, None].numpy()
        if len(roll):
            indices = torch.randint(len(self.lifts), (len(roll),)).numpy()
            data = self.lifts[indices]
            end = self.states.shape[1]
            self.states[roll.numpy()] = data[:, :end]
            for attr in (self.sensor, self.cmd, self.prev, self.slot, self.belt_v):
                width = attr.shape[1]
                attr[roll] = torch.from_numpy(data[:, end:end+width]).float()
                end += width
            self.controls[roll.numpy(), :, 16:19] = self.slot[roll, None].numpy()
        self.refresh()

    def step(self, action):
        prev = self.prev.clone()
        filtered = smooth_commands(action, prev)
        self.roughness = ((filtered-prev)[:, self.arm_cols].square().mean(1)
                          + .6 * (-filtered*prev)[:, self.arm_cols].clamp_min(0).mean(1))
        return super().step(filtered)

    def score(self, cost):
        old = self.stage
        reward, term, trunc, stat = super().score(cost)
        pad, mount, belt = self.contact_forces()
        dist = (self.palms_xyz - self.targets).norm(dim=2)
        held = (pad.amin(-1) > .04) & (dist < .023)
        left, right = held.unbind(1)
        closing_axis = rotate(self.rot[:, 1], self.drives)
        board_axis = rotate(self.quat, self.normal)
        cosine = (closing_axis * board_axis).sum(-1).abs().clamp_max(1)
        gap = dist[:, 1]
        # Reward a parallel closing axis, and finger readiness while approaching.
        ready = (self.q[:, 15] / .43).clamp(0, 1)
        angle = torch.exp(-15 * (1-cosine))
        score = (1.1 * ready + 1.1 * angle + 2.3 * torch.exp(-gap / .032) * angle
                 + .8 * torch.exp(-dist[:, 0] / .012))
        best = torch.where((old == 2) & left, torch.maximum(self.quality, score), self.quality)
        extra = best - self.quality - .28 * self.roughness
        self.quality = best
        clear = (pad[:, 0].amax(-1) < .02) & (self.q[:, 7] < .535)
        self.released |= (self.stage >= 4)
        recontact = self.released & (~clear)
        extra -= 3. * recontact
        # The left fingers must move outside the board or above it, not inward.
        local = rotate(self.quat, self.palms_xyz[:, 0]-self.targets[:, 0], inverse=True)
        margin = local[:, [1, 2]].amax(1)
        value = (margin / .055).clamp(0, 1)
        good = (right & clear & self.released & (self.ends()[:, :, 2].amin(1) > .611)
                & (mount < .03) & (belt < .03))
        peak = torch.where(good, torch.maximum(self.retreat, value), self.retreat)
        extra += 2.5 * (peak - self.retreat)
        self.retreat = peak
        slip = self.released & ~good
        # Finite handoff-only episodes, avoiding the competing insertion reward.
        complete = good & (self.carry_ticks >= 28) & (self.timer >= 45) & (margin > .022)
        extra += 6. * complete - 1.5 * slip
        term |= complete | slip | (self.released & (self.timer >= 70))
        self.returns += extra
        stat[:, 0] = term | trunc
        stat[:, 3] = self.returns
        stat[:, 4] = complete
        return reward + extra, term, trunc, stat
