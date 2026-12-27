"""Construct the additional two-hand motion bases without demonstrations."""

import numpy as np
import torch

from .construct_weights import OUT, construct, export, put
from .fields import responses
from .general import General

DEST = OUT.parent / "DojoNetG"


@torch.no_grad()
def general():
    model = General().eval()
    _, unexpected = model.load_state_dict(construct().state_dict(), strict=False)
    assert not unexpected
    model.look[0, 0] = 1.2
    model.look[0, 7] = -1.2
    put(model.approach.weight, [[1 / 14], [1 / 24]])
    put(model.approach.bias, [0, -18 / 24])
    # Avoid blending incompatible grasp orientations on a reach boundary.
    put(model.span.weight, 100000)
    put(model.span.bias, 0.5 - 100000 * 0.462**2)
    put(model.relay.weight, 100000)
    put(model.relay.bias, [0.5 - 100000 * 0.706**2, 0.5 - 100000 * 0.656**2])
    put(model.shift, [0, -0.001, 0])
    # Align the vertical pinch with the coin body below its visible rim.
    put(model.pinch, [-0.0008, -0.0009, 0])
    for i, side in enumerate((-1, 1)):
        for j, (u, y, z, lean) in enumerate(
            [(0.151, -0.155, 0.96, 0.83), (0.043, -0.175, 0.96, 1.30), (0.0043, -0.175, 0.96, 1.30)]
        ):
            put(model.anchors[i, j], responses(side, u, y, 0.0, z, lean))
    # Each tuple encodes onset, duration, spatial basis index and jaw opening.
    give = [
        (0, 42, 1, 0.45),
        (46, 14, 2, 0.45),
        (64, 10, 3, 0.45),
        (77, 9, 3, 0.10),
        (88, 10, 4, 0.10),
        (98, 17, 5, 0.10),
        (115, 16, 6, 0.10),
        (131, 12, 7, 0.10),
        (144, 9, 8, 0.10),
        (166, 7, 8, 0.55),
        (174, 9, 7, 0.75),
        (184, 14, 6, 1),
        (198, 39, 0, 1),
    ]
    # Independent approach of the receiving gripper.
    take = [
        (93, 31, 1, 0.55),
        (125, 16, 2, 0.50),
        (144, 9, 3, 0.50),
        (155, 8, 3, 0.10),
        (174, 9, 2, 0.10),
        (184, 17, 1, 0.10),
        (201, 24, 4, 0.10),
        (229, 18, 5, 0.10),
        (249, 6, 5, 0.55),
        (257, 11, 4, 1),
        (269, 31, 0, 1),
    ]
    # Share simultaneous temporal units across the two output heads.
    entries = {}
    start = np.r_[np.eye(9)[0], 1, np.eye(6)[0], 1]
    for knots, width, first in ((give, 9, 0), (take, 6, 10)):
        previous = np.r_[np.eye(width)[0], 1]
        for onset, n, g, jaw in knots:
            target = np.r_[np.eye(width)[g], jaw]
            col = entries.setdefault((onset, n), np.zeros_like(start))
            col[first : first + width + 1] = target - previous
            previous = target
    assert len(entries) == model.clock.bias.numel()
    for j, ((onset, n), value) in enumerate(entries.items()):
        model.clock.weight[j, 0] = 1 / n
        model.clock.bias[j] = -onset / n
        put(model.channels.weight[:, j], value)
    put(model.channels.bias, start)
    return model


if __name__ == "__main__":
    export(DEST, general)
