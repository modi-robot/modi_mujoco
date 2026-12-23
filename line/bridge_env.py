"""Additional handoff practice. The task, observations and actions stay unchanged."""
import torch

from bridge_reset import make_bridge_bank
from env import LineTask, rotate


class BridgeTask(LineTask):
    def __init__(self, n, device, training, threads):
        super().__init__(n, device, training, threads)
        self.bank, self.centers, self.frames = (
            torch.from_numpy(a) for a in make_bridge_bank(self.model, count=65))
        # A separate label keeps a start with both hands on the part out of
        # all single-hand pickup and approach counts.
        pattern = torch.tensor([0, 0, 0, 2, 2, 2, 2, 4])
        self.mode[:training] = pattern[self.row[:training] % len(pattern)]
        self.bonus_peak = torch.zeros(n)
        self.carry_ticks = torch.zeros(n, dtype=torch.long)
        self.spawn = torch.full((n,), -1, dtype=torch.long)
        self.span = 0.

    def restart(self, ids, level):
        ids = ids.cpu()
        mode = self.mode[ids]
        pair = ids[mode == 4]
        self.mode[pair] = 2
        super().restart(ids, level)
        self.mode[pair] = 4
        self.bonus_peak[ids] = 0
        self.carry_ticks[ids] = 0
        practice = ids[(mode == 2) | (mode == 4)]
        if not len(practice):
            return
        both = self.mode[practice] == 4
        count = len(practice)
        # Increase the initial separation, retaining some short and long trials.
        u, v, w, x, y = torch.rand(5, count)
        span = max(2, round(64 * self.span))
        limit = torch.where(u < .20, 0, torch.where(u < .32, 64, span))
        idx = torch.where(both, 0, (v * (limit + 1)).long())
        self.spawn[practice] = idx
        state = self.states
        rows = practice.numpy()
        arms = self.bank[idx]
        state[rows, 1:8] = arms[:, 0].numpy()
        state[rows, 14:21] = arms[:, 1].numpy()
        state[rows, 28:31] = self.centers[idx].numpy()
        rg = torch.where(both, .654, .34 + .18 * w)
        state[rows, 21:27] = rg[:, None].numpy()
        self.sensor[practice, :14] = self.frames[idx]
        self.refresh()
        self.cmd[practice] = self.q[practice]
        self.cmd[practice, 7] = .671 + .068 * x
        self.cmd[practice, 15] = torch.where(both, .675 + .058 * y, rg)

    def score(self, cost):
        # The base class alone decides possession, loss, timeout and success.
        # Its stage tensor is replaced, not updated in place, by score().
        prev = self.stage
        reward, terminal, trunc, stat = super().score(cost)
        pad, mount, belt = self.contact_forces()
        offset = self.palms_xyz - self.targets
        dist = offset.norm(dim=2)
        held = (pad.amin(-1) > .04) & (dist < .023)
        left, right = held.unbind(1)
        delta = rotate(self.quat, offset[:, 1], inverse=True)
        gap = dist[:, 1]
        # Reward actual reductions in separation. Extra precision on the two
        # short dimensions of the board; there is no fixed rendezvous point.
        cross = delta[:, [0, 2]].norm(dim=1)
        alignment = 2.0 * torch.exp(-gap / .055) + .9 * torch.exp(-cross / .022)
        proximity = -18 * gap.clamp_max(.48) + alignment
        # At a tight grip, servo load changes before measured finger angle.
        # Only reward unloading the left hand while the right still holds.
        unload = ((.749 - self.cmd[:, 7]) / .225).clamp(0, 1)
        clear = (pad[:, 0].amax(-1) < .02) & (self.q[:, 7] < .535)
        release = 2.5 * unload + .65 * clear + .13 * self.stable.clamp_max(6)
        passing, opening = prev == 2, prev == 3
        value = torch.where(passing, proximity, release)
        good = (passing & left) | (opening & right)
        # Initialise at the measured starting potential, so near starts do
        # not pay an immediate bonus. No points for oscillating or waiting.
        first = good & (self.timer == 1)
        self.bonus_peak[first] = value[first]
        gain = (value - self.bonus_peak).clamp_min(0) * good
        self.bonus_peak = torch.where(good, torch.maximum(self.bonus_peak, value), self.bonus_peak)
        self.bonus_peak.masked_fill_(prev != self.stage, 0.)
        overload = ((pad.amax((1, 2)) - 12.) / 24.).clamp(0, 1)
        extra = gain - .014 * overload * (passing | opening) - .009 * opening
        # A finite bonus for the first half-second of continuous right-only
        # carry, lost permanently on a regrasp, support or slip. No dwell pay.
        carry = (prev == 4) & (self.timer == self.carry_ticks + 1) & (self.carry_ticks < 28)
        independent = right & clear & (self.ends()[:, :, 2].amin(1) > .611)
        keep = carry & independent & (mount < .03) & (belt < .03)
        self.carry_ticks += keep.long()
        extra += .045 * keep + .75 * (keep & (self.carry_ticks == 28))
        self.returns += extra
        stat[:, 3] = self.returns
        return reward + extra, terminal, trunc, stat
