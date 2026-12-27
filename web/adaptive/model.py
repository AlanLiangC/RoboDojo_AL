"""Frozen DojoNet G with low-rank visual residuals."""

import torch
from torch.nn import functional as F

from web.dojonet.general import General
from web.dojonet.model import Encoder, Wrist, param


class Review(Encoder):
    def __init__(self):
        super().__init__()
        self.check = param(1)
        self.repair = param(1)

    def forward(self, rgb):
        initial = super().forward(rgb)
        # A second slot estimate based on spatially coherent dark responses.
        img = rgb[:, 216:281, 64:576].permute(0, 3, 1, 2).float()
        dark = F.conv2d(img, self.colour[5:], self.bias[5:]).clamp(0, 1).amin(1, keepdim=True)
        light = F.avg_pool2d(img[:, :1], (3, 3), 1, (0, 1))
        border = torch.minimum(light[:, :, 2:50], light[:, :, 14:62])
        mask = dark[:, :, 9:57] * (border - 158).clamp(0, 1) * self.slot_prior
        density = F.avg_pool2d(mask, (9, 21), 1, (4, 10)) * 189
        peak = F.max_pool2d(density, (9, 21), 1, (4, 10))
        local = mask * (peak - peak.amax((2, 3), keepdim=True) + 2).clamp(0, 1)
        estimate, mass = self.slot(local)
        # Reject a conflicted first view. The inherited scan gate requests a new image.
        old = initial[:, 3:6]
        conflict = ((old[:, :2] - estimate[:, :2]).square().sum(1, keepdim=True) - 0.006**2) * 1e6
        weak = (23 - mass).clamp(0, 1)
        reject = torch.maximum(weak, conflict.clamp(0, 1)) * self.check
        # Strong local evidence can replace a spurious global moment.
        trust = ((mass - 18) / 4).clamp(0, 1) * self.repair
        disagree = torch.maximum(conflict.clamp(0, 1), ((old[:, 2:] - estimate[:, 2:]).abs() * 40 - 1.6).clamp(0, 1))
        blend = trust * disagree
        slot = old + blend * (estimate - old)
        valid = initial[:, 6:] * (1 - reject * (1 - trust))
        return torch.cat((initial[:, :3], slot, valid), 1)


class Feedback(Wrist):
    def __init__(self):
        super().__init__()
        self.u = param(1, 1, 1, 45)
        self.v = param(1, 1, 158, 1)
        self.left = param(3, 3)
        self.right = param(3, 4)

    def forward(self, lw, rw, right, time, cross, coin, bank):
        base = super().forward(lw, rw, right, time, cross, coin, bank)
        a = lw[:, 196:354, 298:343].float()
        b = rw[:, 196:354, 298:343].float()
        x = a + right * (b - a)
        weight = F.conv2d(x.permute(0, 3, 1, 2), self.colour[:5], self.bias[:5]).clamp(0, 1).amin(1, keepdim=True)
        mass = weight.sum((2, 3), keepdim=True)
        attention = weight / mass.clamp_min(1)
        u = (attention * self.u).sum((2, 3), keepdim=True)
        v = (attention * self.v).sum((2, 3), keepdim=True)
        cov = (attention * (self.u - u) * (self.v - v)).sum((2, 3))
        var = (attention * (self.v - v).square()).sum((2, 3))
        slope = (cov / var.clamp_min(200)).clamp(-0.14, 0.14)
        occupied = ((mass.flatten(1) - 120) / 120).clamp(0, 1)
        z = torch.cat((u.flatten(1).clamp(-5, 5), v.flatten(1).clamp(-25, 25), slope, torch.ones_like(slope)), 1)
        scale = torch.cat((occupied, occupied, occupied), 1) * (1 - self.key(time)[:, 1:].abs()).relu()
        change = F.linear(scale * F.linear(z, self.right), self.left)
        theta = bank[:, 2:3]
        si = theta - theta**3 / 6
        co = 1 - theta**2 / 2
        du, dv, da = change.chunk(3, 1)
        sign = 2 * right - 1
        delta = torch.cat((sign * (du * co - dv * si), sign * (du * si + dv * co), da), 1)
        return torch.cat((base[:, :3], base[:, 3:] + delta), 1)


class Adaptive(General):
    def __init__(self):
        super().__init__()
        self.head = Review()
        self.wrist = Feedback()


class Recovery(Adaptive):
    """Allow an empty wrist to re-excite the inherited grasp sequence once."""

    memory = 29
    slow_swing = False

    def __init__(self):
        super().__init__()
        self.retry = param(1)
        self.window = param(2, 3)
        self.criterion = param(1)
        self.reset_time = param(1)

    def forward(self, rgb, lw, rw, joints, memory):
        command, state = super().forward(rgb, lw, rw, joints, memory[:, :28])
        time = memory[:, :1]
        used = memory[:, 28:29]
        exchange = state[:, 27:28]
        side = self.route(state[:, 4:5]).clamp(0, 1)
        right = side + exchange * (1 - 2 * side)
        a = lw[:, 259:325, 306:334].float()
        b = rw[:, 259:325, 306:334].float()
        image = a + right * (b - a)
        features = F.conv2d(image.permute(0, 3, 1, 2), self.wrist.colour[:5], self.wrist.bias[:5])
        support = features.clamp(0, 1).amin(1).sum((1, 2))[:, None]
        sample = (1 - (time - 104 + 6 * exchange).abs()).relu()
        # Saturated mass gate. No labels or reward input.
        empty = ((self.criterion - support) * 1000).clamp(0, 1)
        reset = self.retry * sample * empty * (1 - used) * state[:, 7:8]
        # Recover the spent time on transport and return, keeping the
        # inherited high-precision closure, transfer and release windows.
        active = ((time - self.window[:1] + 0.5) * 2).clamp(0, 1) - ((time - self.window[1:] + 0.5) * 2).clamp(0, 1)
        if self.slow_swing:
            # A relay checks six steps earlier. Keep the fast arm swing at normal speed.
            swing = (time - 128).clamp(0, 1) - (time - 146).clamp(0, 1)
            next_t = state[:, :1] + used * (active.sum(1, keepdim=True) - swing * exchange) * 0.5
        else:
            next_t = state[:, :1] + used * active.sum(1, keepdim=True) * 0.5
        next_t = next_t + reset * (self.reset_time - next_t)
        return command, torch.cat(
            (next_t, state[:, 1:20], state[:, 20:23] * (1 - reset), state[:, 23:], used + reset), 1
        )


class SmoothRecovery(Recovery):
    """Reopen the retrying jaw over three steps at the return to approach."""

    slow_swing = True

    def forward(self, rgb, lw, rw, joints, memory):
        command, state = super().forward(rgb, lw, rw, joints, memory)
        ramp = ((self.reset_time + 2 - memory[:, :1]) / 3).clamp(0, 1) * memory[:, 28:29]
        side = self.route(state[:, 4:5]).clamp(0, 1)
        right = side + state[:, 27:28] * (1 - 2 * side)
        reduction = 0.35 * ramp
        return torch.cat(
            (
                command[:, :6],
                command[:, 6:7] - reduction * (1 - right),
                command[:, 7:13],
                command[:, 13:] - reduction * right,
            ),
            1,
        ), state
