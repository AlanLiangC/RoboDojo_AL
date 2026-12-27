"""Load the frozen G checkpoint, then populate the new low-rank projections."""

import hashlib
import json

from safetensors.torch import load_file
import torch

from web.dojonet.build_general import DEST as BASE
from web.dojonet.construct_weights import export, put

from .model import Adaptive, Recovery, SmoothRecovery

DEST = BASE.parent / "Adaptive"


@torch.no_grad()
def construct(version=6):
    if version not in (0, 1, 2, 3, 4, 6):
        raise ValueError(version)
    net = (SmoothRecovery if version == 6 else Recovery if version >= 4 else Adaptive)().eval()
    path = BASE / "model.safetensors"
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == json.loads((BASE / "config.json").read_text())["sha256"][path.name]
    )
    missing, extra = net.load_state_dict(load_file(path), strict=False)
    if version >= 4:
        for k in ("retry", "window", "criterion", "reset_time"):
            missing.remove(k)
        put(net.retry, 1)
        put(net.criterion, 55)
        put(net.reset_time, 61)
        put(net.window, [[105, 171, 267], [153, 225, 297]])
    assert not extra and set(missing) == {
        "head.check",
        "head.repair",
        "wrist.u",
        "wrist.v",
        "wrist.left",
        "wrist.right",
    }
    w = net.wrist
    put(w.u, torch.arange(45) - 21.5)
    put(w.v, (torch.arange(158) - 75)[:, None])
    if version >= 1:
        net.head.check.fill_(1)
        net.relay.bias[1] = 0.5 - 100000 * 0.61**2
        put(w.left, torch.diag(torch.tensor([0.00008, -0.00014, 0.65])))
        put(w.right, [[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0]])
    if version >= 2:
        net.head.repair.fill_(1)
        put(w.left, torch.diag(torch.tensor([0.000035, -0.00017, 0.65])))
        put(w.right, [[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0]])
    if version == 3:
        # Stretch the opening impulse across the end of the descent.
        put(net.pulse.weight[9], 1 / 12)
        put(net.pulse.bias[9], -232 / 12)
        # Receiving gripper opens from 0.10 to 0.55 just before retreat.
        k = int(torch.nonzero((net.channels.weight[-1] - 0.45).abs() < 0.00001)[0, 0])
        put(net.clock.weight[k], 1 / 11)
        put(net.clock.bias[k], -245 / 11)
    return net


@torch.no_grad()
def without_delta():
    """Keep the complete final graph, zero just the added wrist output matrix."""
    net = construct()
    net.wrist.left.zero_()
    return net


if __name__ == "__main__":
    export(DEST, construct)
