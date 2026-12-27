"""Shared sensorimotor circuit for the two arms, with fixed synapses."""

import torch
from torch import nn
from torch.nn import functional as F


class Coupled(nn.Module):
    memory = 2 * (256 + 256 + 6)

    def __init__(self):
        super().__init__()
        self.patch = nn.Conv2d(6, 24, 3, padding=1, bias=False)
        self.texture = nn.Linear(24 * 24, 128, bias=False)
        self.grid = nn.Linear(6 * 4 * 24, 128, bias=False)
        self.eye = nn.Linear(256, 256, bias=False)
        self.recur = nn.Linear(256, 256, bias=False)
        self.body = nn.Linear(6, 256, bias=False)
        self.read = nn.Linear(256, 7, bias=False)
        self.leak = nn.Parameter(torch.zeros(1, 256))
        self.centre = nn.Parameter(torch.zeros(1, 7))
        self.gain = nn.Parameter(torch.zeros(1, 7))
        self.mirror = nn.Parameter(torch.ones(2, 6))
        self.feedback = nn.Parameter(torch.zeros(2))
        self.requires_grad_(False)

    def features(self, rgb, lw, rw):
        x = torch.cat([rgb, lw, rw]).permute(0, 3, 1, 2).float() / 127.5 - 1
        x = F.avg_pool2d(x, 4, 4)
        fine = x - F.avg_pool2d(x, 5, 1, 2, count_include_pad=False)
        # Density of local contrast in the surrounding region.
        power = fine.square().mean(1, keepdim=True)
        surround = F.avg_pool2d(F.avg_pool2d(power, 4, 4), 7, 1, 3, count_include_pad=False)
        surround = F.interpolate(surround, scale_factor=4.0, mode="nearest")
        w = torch.relu(power - 0.0025) / (surround + 0.0025)
        w = w / (1 + w * 0.05)
        features = torch.tanh(self.patch(torch.cat((fine * 5, x), 1)))
        # Each arm gets a mirrored half of the head view and its own wrist.
        f = torch.cat([features * w, w], 1)
        head = torch.cat([f[:1, :, :, :80], f[:1, :, :, 80:].flip(3)])
        wrist = F.avg_pool2d(torch.cat([f[1:2], f[2:3].flip(3)]), (1, 2))
        views = torch.cat([head, wrist])
        tokens = views[:, :24].flatten(2)
        gram = torch.bmm(tokens, tokens.transpose(1, 2)) / 9600
        pooled = self.texture(gram.flatten(1))
        spatial = self.grid(F.avg_pool2d(views[:, :24], 20, 20).flatten(1))
        return spatial, pooled

    def encode(self, rgb, lw, rw):
        spatial, pooled = self.features(rgb, lw, rw)
        z = torch.cat((spatial, pooled), 1)
        return torch.tanh(z[:2] + 0.42 * z[2:])

    def advance(self, z, joints, memory):
        old, avg, prev = memory.reshape(2, -1).split([256, 256, 6], 1)
        q = joints.reshape(2, 6) * self.mirror
        # Visual novelty and recent motion share the same arm-specific circuit.
        # No updates to any projection matrix.
        u = self.eye(z)
        delta = u - avg
        movement = self.body(q - prev)
        drive = u - 0.68 * u.flip(0) + self.feedback[0] * delta + self.feedback[1] * movement * delta
        h = old + self.leak * (torch.tanh(self.recur(old) + drive) - old)
        target = self.centre + self.gain * torch.tanh(self.read(h))
        arm = q + 0.045 * torch.tanh((target[:, :6] - q) * 1.8)
        action = torch.cat((arm * self.mirror, torch.sigmoid(target[:, 6:])), 1)
        state = torch.cat((h, avg + 0.20 * delta, q), 1)
        return action.reshape(1, 14), state.reshape(1, -1)

    def forward(self, rgb, lw, rw, joints, memory):
        return self.advance(self.encode(rgb, lw, rw), joints, memory)


class Lateral(Coupled):
    """Suppress a local response if its neighbourhood is already active."""

    def features(self, rgb, lw, rw):
        x = torch.cat([rgb, lw, rw]).permute(0, 3, 1, 2).float() / 127.5 - 1
        x = F.avg_pool2d(x, 4, 4)
        fine = x - F.avg_pool2d(x, 5, 1, 2, count_include_pad=False)
        power = fine.square().mean(1, keepdim=True)
        # Surround inhibition without suppressing an isolated active centre.
        broad = F.avg_pool2d(power, 15, 1, 7, count_include_pad=False)
        local = F.avg_pool2d(power, 7, 1, 3, count_include_pad=False)
        ring = torch.relu(broad - (49 / 225) * local)
        inhibition = 1 / (1 + 500 * ring)
        w = torch.relu(power - 0.003) / (power + 0.015) * inhibition.square()
        features = torch.tanh(self.patch(torch.cat((fine * 5, x), 1)))
        f = features * w
        head = torch.cat([f[:1, :, :, :80], f[:1, :, :, 80:].flip(3)])
        wrist = F.avg_pool2d(torch.cat([f[1:2], f[2:3].flip(3)]), (1, 2))
        views = torch.cat([head, wrist])
        tokens = views.flatten(2)
        gram = torch.bmm(tokens, tokens.transpose(1, 2)) / 9600
        texture = self.texture(gram.flatten(1))
        grid = self.grid(F.avg_pool2d(views, 20, 20).flatten(1))
        return grid, texture

    def encode(self, rgb, lw, rw):
        spatial, texture = self.features(rgb, lw, rw)
        # The pooled context is accessible on either side. Spatial drive stays local.
        z = torch.cat((spatial, texture + 0.75 * texture.flip(0)), 1)
        return torch.tanh(z[:2] + 0.25 * z[2:])
