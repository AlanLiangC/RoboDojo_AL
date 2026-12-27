"""Deterministic initialization. No data, objective, optimizer or weight search."""

import math

import torch

from web.dojonet.construct_weights import OUT, export

from .model import Base, Local, Reservoir

DEST = OUT.parent / "BlackBox"


@torch.no_grad()
def construct(version=2):
    g = torch.Generator().manual_seed(314159)
    net = (Base, Local, Reservoir)[version]().eval()
    for layer, scale in (
        (net.patch, 2.5),
        (net.mix, 1.6),
        (net.project, 4.0),
        (net.vision, 0.75),
        (net.proprio, 0.12),
        (net.hidden, 1.7),
        (net.output, 1.5),
    ):
        layer.weight.normal_(0, scale / math.sqrt(layer.in_features), generator=g)
    q, _ = torch.linalg.qr(torch.randn(512, 512, generator=g))
    angle = torch.rand(256, generator=g) * 1.2 + 0.04
    r = torch.zeros(512, 512)
    r[::2, ::2] = r[1::2, 1::2] = torch.diag(angle.cos())
    r[::2, 1::2] = -torch.diag(angle.sin())
    r[1::2, ::2] = torch.diag(angle.sin())
    net.rec.weight.copy_(1.16 * q @ r @ q.T)
    net.leak.uniform_(0.10, 0.34, generator=g)
    net.centre.copy_(torch.tensor([[0, 0.55, 0.55, -0.45, 0, 0, 0], [0, 0.55, 0.55, -0.45, 0, 0, 0]]))
    net.gain.copy_(torch.tensor([0.64, 0.72, 0.72, 0.7, 0.58, 1.4, 3.5]))
    net.speed.fill_(0.045)
    if version >= 1:
        net.contrast.copy_(torch.tensor([0.008, 0.035, 0.026, 0.00065]))
        net.centre.copy_(
            torch.tensor([[-0.18, 1.32, 1.03, -1.15, 0, -1.38, 0.2], [0.18, 1.32, 1.03, -1.15, 0, 1.38, 0.2]])
        )
        net.gain.copy_(torch.tensor([0.44, 0.25, 0.21, 0.21, 0.18, 0.48, 3.0]))
        net.proprio.weight.mul_(0.25)
    if version == 2:
        net.pool.weight.normal_(0, 50 / math.sqrt(net.pool.in_features), generator=g)
        net.centre.copy_(
            torch.tensor([[-0.2, 1.42, 1.08, -1.20, 0, -1.57, 1.4], [0.28, 1.40, 1.08, -1.20, 0, 1.48, 1.4]])
        )
        net.gain.copy_(torch.tensor([0.33, 0.16, 0.16, 0.18, 0.18, 0.37, 3.7]))
        net.rec.weight.mul_(1.07)
    return net


if __name__ == "__main__":
    export(DEST, construct)
