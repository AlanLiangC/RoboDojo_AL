"""A frozen visual reservoir. No clock, action sequence, or task variables."""

import torch
from torch import nn
from torch.nn import functional as F


class Base(nn.Module):
    memory = 512

    def __init__(self):
        super().__init__()
        self.patch = nn.Linear(48, 64, bias=False)
        self.mix = nn.Linear(64, 32, bias=False)
        self.project = nn.Linear(3 * 48 * 32, 256, bias=False)
        self.vision = nn.Linear(256, 512, bias=False)
        self.proprio = nn.Linear(12, 512, bias=False)
        self.rec = nn.Linear(512, 512, bias=False)
        self.hidden = nn.Linear(512, 256, bias=False)
        self.output = nn.Linear(256, 14, bias=False)
        self.leak = nn.Parameter(torch.zeros(1, 512))
        self.centre = nn.Parameter(torch.zeros(1, 2, 7))
        self.gain = nn.Parameter(torch.zeros(1, 2, 7))
        self.speed = nn.Parameter(torch.zeros(1, 1, 6))
        self.requires_grad_(False)

    def encode(self, rgb, lw, rw):
        x = torch.cat([rgb, lw, rw], 0).permute(0, 3, 1, 2).float() / 127.5 - 1
        x = F.avg_pool2d(x, 4, 4)
        # Include both local contrast and low-frequency information.
        x = x - 0.80 * F.avg_pool2d(x, 5, 1, 2, count_include_pad=False)
        tokens = F.pixel_unshuffle(x, 4).permute(0, 2, 3, 1)
        f = self.mix(F.gelu(self.patch(tokens)))
        blocks = F.avg_pool2d(f.permute(0, 3, 1, 2), 5, 5)
        return torch.tanh(self.project(blocks.reshape(1, -1)))

    def advance(self, encoding, joints, memory):
        drive = self.vision(encoding) + self.proprio(joints)
        state = memory + self.leak * (torch.tanh(self.rec(memory) + drive) - memory)
        z = self.output(torch.tanh(self.hidden(state))).reshape(1, 2, 7)
        u = self.centre + self.gain * torch.tanh(z)
        current = joints.reshape(1, 2, 6)
        q = current + self.speed * torch.tanh((u[:, :, :6] - current) * 1.8)
        jaw = torch.sigmoid(u[:, :, 6:])
        return torch.cat((q, jaw), 2).reshape(1, 14), state

    def forward(self, rgb, lw, rw, joints, memory):
        return self.advance(self.encode(rgb, lw, rw), joints, memory)


class Local(Base):
    def __init__(self):
        super().__init__()
        self.contrast = nn.Parameter(torch.zeros(4), requires_grad=False)

    def tokens(self, rgb, lw, rw):
        x = torch.cat([rgb, lw, rw], 0).permute(0, 3, 1, 2).float() / 127.5 - 1
        x = F.avg_pool2d(x, 4, 4)
        # Include both local contrast and low-frequency information.
        residual = x - F.avg_pool2d(x, 5, 1, 2, count_include_pad=False)
        energy = F.avg_pool2d(residual.square().mean(1, keepdim=True), 15, 1, 7, count_include_pad=False)
        c = self.contrast
        x = c[0] * x + c[1] * residual + c[2] * residual * torch.relu(residual.abs() - 0.045) / (c[3] + energy)
        tokens = F.pixel_unshuffle(x, 4).permute(0, 2, 3, 1)
        return self.mix(F.gelu(self.patch(tokens)))

    def spatial(self, f):
        blocks = F.avg_pool2d(f.permute(0, 3, 1, 2), 5, 5)
        return self.project(blocks.reshape(1, -1))

    def encode(self, rgb, lw, rw):
        return torch.tanh(self.spatial(self.tokens(rgb, lw, rw)))


class Reservoir(Local):
    """Mix a spatial code with a permutation-invariant second-order code."""

    def __init__(self):
        super().__init__()
        self.pool = nn.Linear(3 * 32 * 32, 64, bias=False)
        self.requires_grad_(False)

    def components(self, f):
        v = torch.tanh(f).reshape(3, -1, 32)
        gram = torch.bmm(v.transpose(1, 2), v) / v.shape[1]
        return self.spatial(f), self.pool(gram.reshape(1, -1))

    def encode(self, rgb, lw, rw):
        x, y = self.components(self.tokens(rgb, lw, rw))
        return torch.tanh(torch.cat([x[:, :192], 0.125 * x[:, 192:] + y], 1))
