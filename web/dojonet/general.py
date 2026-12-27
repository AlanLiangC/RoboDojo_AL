"""DojoNet G. Additional active-view and bimanual motor pathways."""

import torch

from .model import Dense, DojoNet, param


def mix(x, y, w):
    return (1 - w) * x + w * y


def smooth(x):
    u = x.clamp(0, 1)
    return u * u * (3 - 2 * u)


class General(DojoNet):
    memory = 28

    def __init__(self):
        super().__init__()
        self.look = param(1, 14)
        self.approach = Dense(1, 2)
        self.relay = Dense(1, 2)
        self.anchors = param(2, 3, 6)
        self.clock = Dense(1, 22)
        self.channels = Dense(22, 17)
        self.shift = param(1, 3)
        self.pinch = param(1, 3)

    def forward(self, rgb, lw, rw, joints, memory):
        time = memory[:, :1]
        t = time + self.rate
        write = (1 - time).clamp(0, 1)
        fresh = self.head(rgb)
        # Reserve a second view from the head camera if the fingers obscure a target.
        seen = (
            fresh[:, 6:7]
            * ((0.34 - fresh[:, 5:6].abs()) * 10000).clamp(0, 1)
            * ((fresh[:, 3:4].abs() - 0.24) * 10000).clamp(0, 1)
        )
        nonempty = rgb[:, 185:295, 64:576, 0].float().mean((1, 2))[:, None].clamp(0, 1)
        scan = mix(memory[:, 26:27], (1 - seen) * nonempty, write)
        repeat = (1 - (time - 18).abs()).relu() * scan
        features = mix(memory[:, 1:8], fresh, write + repeat)
        home = mix(memory[:, 8:20], joints, write)
        coin, bank, valid = features[:, :3], features[:, 3:6], features[:, 6:]
        right = self.route(bank[:, :1]).clamp(0, 1)
        side = right * 2 - 1
        mirror = torch.cat([side, side * 0 + 1, side], 1)
        c = coin * mirror
        b = bank * mirror
        d2 = (c[:, 0:1] - 0.3).square() + (c[:, 1:2] + 0.45).square()
        cross = self.span(d2).clamp(0, 1)
        # Saturated distance and yaw-dependent reach gates.
        gates = self.relay(d2).clamp(0, 1)
        route = torch.maximum(gates[:, :1], gates[:, 1:] * ((c[:, 2:3] + 0.05) * 10000).clamp(0, 1))
        exchange = mix(memory[:, 27:28], route, write + repeat)
        # Align the local features to the active hand and effective phase.
        choose = mix(right, 1 - right, exchange * (1 - (time - 100).clamp(0, 1)))
        tick = time - 16 * exchange * ((time - 100) / 40).clamp(0, 1)
        direct = cross * (1 - exchange)
        correction = self.wrist(lw, rw, choose, tick, direct, coin, bank)
        residual = memory[:, 20:26] + correction
        state = torch.cat([t, features, home, residual, scan, exchange], 1)
        c = c + mirror * residual[:, :3] * self.blend(t).clamp(0, 1)
        # Apply the handover bias only after the receiver's wrist observation.
        offset = exchange * self.shift * smooth((time - 229) / 9)
        b = b + mirror * residual[:, 3:] + direct * self.compensation + offset

        def select(x):
            lft, rgt = x.chunk(2, dim=1)
            return mix(lft, rgt, right)

        def other(x):
            lft, rgt = x.chunk(2, dim=1)
            return mix(rgt, lft, right)

        def control(weights, features):
            arm = (weights[:, :-1, None] * features).sum(1)
            return torch.cat([arm, weights[:, -1:]], 1)

        # First temporal basis is compressed only on the second-view path.
        delay = smooth(self.approach(t))
        pulse = smooth(self.pulse(t))
        pulse = torch.cat([mix(pulse[:, :1], delay[:, 1:], scan), pulse[:, 1:]], 1)
        pick = select(mix(self.local(c), self.reach(c), cross)).reshape(1, 5, 6)
        carry = select(self.transit(self.place.angle(b[:, 2:3])))
        centre = torch.cat([(c[:, :2] + b[:, :2]) * 0.5, b[:, 2:3]], 1)
        mid = mix(select(self.place(centre))[:, :6], carry, cross)
        end = select(self.place(b)).reshape(1, 2, 6)
        h = select(home)
        latent = torch.cat((h[:, None], pick, mid[:, None], end), 1)
        single = control(self.mix(pulse), latent)
        idle = torch.cat([other(home), 1 + time * 0], 1)

        # Auxiliary hand grasps vertically. The transfer location is independent
        # of the coin and bank positions. All mixing occurs inside the graph.
        reflected = torch.cat([-c[:, :1], c[:, 1:2], -c[:, 2:]], 1)
        reflected = reflected + self.pinch * self.blend(t).clamp(0, 1)
        donor = other(self.local(reflected)).reshape(1, 5, 6)
        a0 = self.anchors[0:1]
        a1 = self.anchors[1:2]
        giver = torch.cat([other(home)[:, None], donor, mix(a1, a0, right)], 1)
        receiver = torch.cat([h[:, None], mix(a0, a1, right), end], 1)
        pulses = smooth(self.clock(t))
        pulses = torch.cat([mix(pulses[:, :1], delay[:, 1:], scan), pulses[:, 1:]], 1)
        coeff = self.channels(pulses)
        off = control(coeff[:, :10], giver)
        on = control(coeff[:, 10:17], receiver)
        free = mix(idle, off, exchange)
        main = mix(single, on, exchange)
        target = torch.cat([mix(main, free, right), mix(free, main, right)], 1)
        rest = torch.cat([home[:, :6], time * 0 + 1, home[:, 6:], time * 0 + 1], 1)
        start = scan * (1 - (time - 17).clamp(0, 1))
        pose = mix(rest, target, valid * (1 - start))
        command = pose + self.look * scan * (delay[:, :1] - delay[:, 1:])
        return command, state
