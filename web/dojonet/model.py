"""DojoNet, batch-one NHWC RGB / proprioception to recurrent joint targets.

Only differentiable tensor layers live here. There are no calls to simulators,
motion planners, inverse kinematics, or image processing libraries.
"""

import torch
from torch import nn
import torch.nn.functional as F


def param(*shape):
    return nn.Parameter(torch.zeros(*shape), requires_grad=False)


class Dense(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()
        self.weight = param(outputs, inputs)
        self.bias = param(outputs)

    def forward(self, x):
        return F.linear(x, self.weight, self.bias)


class MomentPool(nn.Module):
    """Local attention with first and centred second order positional features."""

    def __init__(self, h, w, wrist=False):
        super().__init__()
        self.x = param(1, 1, h, w)
        self.y = param(1, 1, h, w if wrist else 1)
        self.in_rot = Dense(1, 129)
        self.out_rot = Dense(129, 1)
        self.project = Dense(3, 3)

    def forward(self, m):
        mass = m.sum((2, 3), keepdim=True)
        p = m / mass.clamp_min(1)

        def avg(t):
            return (p * t).sum((2, 3), keepdim=True)

        x, y = avg(self.x), avg(self.y)
        u, v = self.x - x, self.y - y
        r = avg(2 * u * v) / avg(u * u - v * v).clamp_min(1.0e-7)
        angle = self.out_rot(F.relu(self.in_rot(r.flatten(1).clamp(-4, 4))))
        return self.project(torch.cat([x.flatten(1), y.flatten(1), angle], 1)), mass.flatten(1)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.colour = param(8, 3, 1, 1)
        self.bias = param(8)
        self.coin = MomentPool(110, 490)
        self.slot = MomentPool(48, 512)
        self.surround = param(2, 1, 11, 3)
        self.slot_prior = param(1, 1, 1, 512)
        self.detector = param(4)

    def forward(self, rgb):
        img = rgb[:, 185:295, 64:576].permute(0, 3, 1, 2).float()
        y = F.conv2d(img, self.colour, self.bias).clamp(0, 1)
        gold = y[:, :5, :, 11:-11].amin(1, keepdim=True)
        # Compact gold groups get more attention than isolated reflections.
        context = F.avg_pool2d(gold, 19, 1, 9) * 361
        peak = F.max_pool2d(context, 11, 1, 5)
        weight = (peak - peak.amax((2, 3), keepdim=True) + self.detector[0]).clamp(0, 1)
        c, n = self.coin(gold * weight)
        dark = y[:, 5:, 40:88].amin(1, keepdim=True)
        bright = F.conv2d(img[:, :1, 35:93], self.surround, padding=(0, 1))
        valley = (bright - self.detector[1]).clamp(0, 1).amin(1, keepdim=True)
        valley = valley * (F.avg_pool2d(img[:, :1, 31:97], 19, 1, (0, 9)) - 165).clamp(0, 1)
        b, m = self.slot(dark * valley * self.slot_prior)
        confidence = ((n - self.detector[2]) * (m - self.detector[3]).relu()).clamp(0, 1)
        return torch.cat((c, b, confidence), 1)


class Wrist(nn.Module):
    """Motor-aligned local features. Both hands share the same kernels."""

    def __init__(self):
        super().__init__()
        self.colour = param(8, 3, 1, 1)
        self.bias = param(8)
        self.steep = MomentPool(228, 99, True)
        self.vertical = MomentPool(228, 99, True)
        self.slit = MomentPool(124, 71, True)
        self.offset = param(2)
        self.key = Dense(1, 2)

    def forward(self, lw, rw, right, time, cross, coin, bank):
        left = lw[:, 86:378, 271:370].float()
        r = rw[:, 86:378, 271:370].float()
        x = left + right * (r - left)
        h = F.conv2d(x.permute(0, 3, 1, 2), self.colour, self.bias).clamp(0, 1)
        gold = h[:, :5, 64:].amin(1, keepdim=True)
        dark = h[:, 5:, :124, 14:-14].amin(1, keepdim=True)
        steep, _ = self.steep(gold)
        vertical, n = self.vertical(gold)
        slit, m = self.slit(dark)
        # Product gates on the local, rotated error features. A grazing view
        # supplies reliable information mainly across the coin.
        u, v, a = steep.chunk(3, 1)
        transverse = v * (1 - 0.5 * a * a) - u * a
        delta = torch.cat((-a * transverse, (1 - 0.5 * a * a) * transverse, a), 1)
        good = ((a.abs() - 0.045) * 100).clamp(0, 1)
        local = vertical * (1 - cross) + cross * good * delta

        def rotate(p, theta):
            u, v, a = p.chunk(3, 1)
            co = 1 - theta**2 / 2 + theta**4 / 24
            si = theta - theta**3 / 6
            return torch.cat([co * u - si * v, si * u + co * v, a], 1) * (2 * right - 1) * self_sign

        self_sign = torch.cat([1 + right * 0, 1 + right * 0, 2 * right - 1], 1)
        dc = rotate(local, coin[:, 2:3])
        db = rotate(slit, bank[:, 2:3])
        zero = right * 0
        dc = dc + torch.cat([(1 - cross) * (2 * right - 1) * self.offset[0], zero, zero], 1)
        db = db + torch.cat([zero, zero + self.offset[1], zero], 1)
        gate = (1 - self.key(time).abs()).relu()

        def quality(error, amount, limit):
            return (
                (amount - 44).clamp(0, 1)
                * (1 - (error[:, :2].square().sum(1, keepdim=True) / limit**2 - 1).relu() * 10).relu()
                * (1 - (error[:, 2:3].abs() - 0.4).relu() * 20).relu()
            )

        return torch.cat(
            [dc * gate[:, :1] * quality(dc, n, 0.012), db * gate[:, 1:] * (1 - cross) * quality(db, m, 0.008)], 1
        )


class CubicBasis(nn.Module):
    """Compact cardinal cubic activation at affine preactivations."""

    def __init__(self, width):
        super().__init__()
        self.affine = Dense(1, width)

    def forward(self, x):
        d = self.affine(x).abs().clamp(max=2)
        a = (1 - d).relu()
        b = 2 - d
        return (1 - 2 * a) * a * a + (0.5 * b - 0.5) * b * b


class Field(nn.Module):
    def __init__(self, shape, out):
        super().__init__()
        x, y, a = shape
        self.u, self.v, self.angle = CubicBasis(x), CubicBasis(y), CubicBasis(a)
        self.readout = Dense(x * y * a, out)

    def forward(self, x):
        u = self.u(x[:, 0:1])
        v = self.v(x[:, 1:2])
        a = self.angle(x[:, 2:3])
        uv = (u.unsqueeze(2) * v.unsqueeze(1)).flatten(1)
        return self.readout((uv.unsqueeze(2) * a.unsqueeze(1)).flatten(1))


class DojoNet(nn.Module):
    memory = 26

    def __init__(self):
        super().__init__()
        self.head = Encoder()
        self.wrist = Wrist()
        self.blend = Dense(1, 1)
        self.reach = Field((26, 16, 27), 60)
        self.local = Field((24, 14, 21), 60)
        self.place = Field((22, 14, 13), 24)
        self.transit = Dense(13, 12)
        self.route = Dense(1, 1)
        self.span = Dense(1, 1)
        self.pulse = Dense(1, 12)
        self.mix = Dense(12, 10)
        self.compensation = param(1, 3)
        self.rate = param(1)

    def forward(self, rgb, lw, rw, joints, memory):
        time = memory[:, :1]
        write = (1 - time).clamp(0, 1)
        features = write * self.head(rgb) + (1 - write) * memory[:, 1:8]
        home = write * joints + (1 - write) * memory[:, 8:20]
        t = time + self.rate
        c, b, valid = features[:, :3], features[:, 3:6], features[:, 6:]
        right = self.route(b[:, :1]).clamp(0, 1)
        side = right * 2 - 1
        mirror = torch.cat([side, side * 0 + 1, side], 1)
        c = c * mirror
        b = b * mirror
        d2 = (c[:, 0:1] - 0.3).square() + (c[:, 1:2] + 0.45).square()
        cross = self.span(d2).clamp(0, 1)
        residual = memory[:, 20:] + self.wrist(lw, rw, right, time, cross, features[:, :3], features[:, 3:6])
        state = torch.cat([t, features, home, residual], 1)
        c = c + mirror * residual[:, :3] * self.blend(t).clamp(0, 1)
        b = b + mirror * residual[:, 3:] + cross * self.compensation

        def select(x):
            left, r = x.chunk(2, dim=1)
            return (1 - right) * left + right * r

        pick = select(self.reach(c) * cross + self.local(c) * (1 - cross)).reshape(1, 5, 6)
        carry = select(self.transit(self.place.angle(b[:, 2:3])))
        centre = torch.cat([(c[:, :2] + b[:, :2]) * 0.5, b[:, 2:3]], 1)
        mid = cross * carry + (1 - cross) * select(self.place(centre))[:, :6]
        end = select(self.place(b)).reshape(1, 2, 6)
        h = select(home)
        latent = torch.cat((h[:, None], pick, mid[:, None], end), 1)
        g = self.pulse(t).clamp(0, 1)
        coeff = self.mix(g * g * (3 - 2 * g))
        arm = (coeff[:, :9, None] * latent).sum(1)
        control = torch.cat((arm, coeff[:, 9:]), 1)

        def output(q, gate):
            base = torch.cat([q, 1 + time * 0], 1)
            return base + valid * gate * (control - base)

        return torch.cat([output(home[:, :6], 1 - right), output(home[:, 6:], right)], 1), state
