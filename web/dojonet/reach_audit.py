"""Offline geometric diagnostic for the deposit_coin motor networks.

Replace visual modules with ideal synthetic features and zero wrist feedback.
Test the actual frozen motor heads in isolation. This is NOT a task score.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from safetensors.torch import load_file
import torch

from .build_general import DEST
from .construct_weights import OUT
from .general import General
from .model import DojoNet


def fingertip(q, side):
    """X5 forward kinematics in the robot base frame, in metres."""
    q1, q2, q3, q4, q5, _ = q.T
    base = q1 + np.pi / 2
    alpha = np.pi - q2
    beta = q3 - q2 + np.arctan2(0.056, 0.245)
    pitch = q2 - q3 - q4
    forearm = np.hypot(0.245, 0.056)
    reach = 0.06775 + 0.18652 * np.cos(q5)
    radial = 0.02 + 0.264 * np.cos(alpha) + forearm * np.cos(beta) + reach * np.cos(pitch)
    normal = 0.0005 + 0.18652 * np.sin(q5)
    x = 0.3 * side + radial * np.cos(base) + normal * np.sin(base)
    y = -0.45 + radial * np.sin(base) - normal * np.cos(base)
    z = 0.8655 + 0.264 * np.sin(alpha) + forearm * np.sin(beta) - reach * np.sin(pitch)
    return np.column_stack((x, y, z))


class ZeroCorrection(torch.nn.Module):
    def forward(self, *args):
        return torch.zeros(1, 6)


@torch.no_grad()
def evaluate(network, folder, points):
    net = network().eval()
    net.load_state_dict(load_file(folder / "model.safetensors"))
    net.wrist = ZeroCorrection()
    home = torch.zeros(1, 12)

    class IdealHead(torch.nn.Module):
        def forward(self, image):
            return image[:, 0, :7, 0]

    net.head = IdealHead()

    def test_one(features):
        # Keep a nonempty red-channel patch for General’s visibility check.
        blank = features[None, None, :, None].expand(1, 296, 7, 1)
        blank = torch.nn.functional.pad(blank, (0, 0, 0, 64), value=1)
        # Inject ideal features at the head output, keeping routing inside forward.
        _, m = net(blank, blank, blank, home, torch.zeros(1, net.memory))

        def sample(t):
            return net(blank, blank, blank, home, torch.cat([t, m[:, 1:]], 1))[0]

        pick = sample(torch.tensor([[86.0]]))
        exchange = m[:, 27:28] if net.memory == 28 else torch.zeros(1, 1)
        lift = sample(123 - 9 * exchange)
        return torch.cat([pick, lift], 1)

    values = torch.from_numpy(points.astype(np.float32))
    actions = torch.cat([torch.vmap(test_one)(x) for x in values.split(256)]).numpy()
    pick, lift = np.split(actions.reshape(-1, 28), 2, axis=1)
    right = pick[:, 13] < pick[:, 6]

    def tip(action):
        joints = np.where(right[:, None], action[:, 7:13], action[:, :6])
        return fingertip(joints.astype(float), np.where(right, 1, -1))

    start, end = tip(pick), tip(lift)
    # Both grasp styles target the same horizontal centre. Their nominal
    # depths differ, so test horizontal alignment and the 0.90 m lifted pose.
    xy = points[:, :2]
    error = (
        np.maximum(
            np.linalg.norm(start[:, :2] - xy, axis=1),
            np.linalg.norm(end - np.column_stack([xy, np.full(len(xy), 0.90)]), axis=1),
        )
        * 1000
    )
    assert np.isfinite(error).all()
    worst = error.argmax()
    return error, dict(
        points=len(points),
        within_3mm=int((error <= 3).sum()),
        over_10mm=int((error > 10).sum()),
        p95_mm=float(np.percentile(error, 95)),
        max_mm=float(error[worst]),
        worst_input=points[worst].tolist(),
    )


def main():
    torch.set_num_threads(2)
    x, y, a, b = np.meshgrid(
        np.linspace(-0.43, 0.43, 87), np.linspace(-0.2, -0.05, 16), np.deg2rad(np.arange(-30, 31, 5)), [-0.35, 0.35]
    )
    points = np.stack([x, y, a, b, np.full_like(x, -0.175), np.zeros_like(x), np.ones_like(x)], axis=-1).reshape(-1, 7)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--map", type=Path, help="Save errors in tenths of a millimetre, indexed by bank side, yaw, y and x"
    )
    args = parser.parse_args()
    stats = {}
    maps = {}
    for model, folder in [(DojoNet, OUT), (General, DEST)]:
        errors, stats[folder.name] = evaluate(model, folder, points)
        if args.map:
            maps[folder.name] = np.rint(10 * errors.reshape(x.shape).transpose(3, 2, 0, 1)).astype(int).tolist()
    if args.map:
        args.map.write_text(json.dumps(maps, separators=(",", ":")) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
