"""Fixed initialization with tied bilateral weights."""

import math

import torch

from web.dojonet.construct_weights import OUT, export

from .model import Coupled, Lateral

DEST = OUT.parent / "Coupled"


@torch.no_grad()
def construct(version=1):
    g = torch.Generator().manual_seed(314159)
    net = (Coupled, Lateral)[version]().eval()
    for layer, scale in (
        (net.patch, 1.25),
        (net.grid, 5),
        (net.texture, 10),
        (net.eye, 1.3),
        (net.body, 12),
        (net.read, 2.6),
    ):
        layer.weight.normal_(0, scale / math.sqrt(layer.weight[0].numel()), generator=g)
    basis, _ = torch.linalg.qr(torch.randn(256, 256, generator=g))
    theta = torch.rand(128, generator=g) * 1.4 + 0.15
    rot = torch.zeros(256, 256)
    rot[::2, ::2] = rot[1::2, 1::2] = torch.diag(theta.cos())
    rot[::2, 1::2] = -torch.diag(theta.sin())
    rot[1::2, ::2] = torch.diag(theta.sin())
    net.recur.weight.copy_(1.14 * basis @ rot @ basis.T)
    net.leak.uniform_(0.12, 0.40, generator=g)
    net.mirror[1].copy_(torch.tensor([-1, 1, 1, 1, -1, -1]))
    net.centre.copy_(torch.tensor([-0.24, 1.42, 1.08, -1.20, 0, -1.53, 0.65]))
    net.gain.copy_(torch.tensor([0.43, 0.21, 0.21, 0.22, 0.18, 0.41, 4.0]))
    net.feedback.copy_(torch.tensor([2.0, 4.0]))
    if version == 1:
        net.grid.weight.mul_(30)
        net.texture.weight.mul_(300)
        net.read.weight.mul_(0.63)
        net.centre[0, 6] = -0.50
        net.feedback.copy_(torch.tensor([1.6, 6.0]))
    return net


def ablation():
    net = construct()
    net.feedback.zero_()
    return net


if __name__ == "__main__":
    export(DEST, construct)
