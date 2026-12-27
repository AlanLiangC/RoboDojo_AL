"""Offline synthesis of output projections for cubic product networks.

Coordinates are a regular workspace lattice, independent of task layouts.
The graph only uses the resulting matrices. This module never runs in deployment.
"""

import numpy as np

# (first centre, spacing, count) for lateral position, depth and yaw.
# The lateral coordinate is mirrored for the two bases.
GRIDS = {
    "reach": ((-0.44, 0.02, 26), (-0.26, 0.016, 16), (-0.78, 0.06, 27)),
    "local": ((-0.12, 0.025, 24), (-0.26, 0.02, 14), (-0.8, 0.08, 21)),
    "place": ((-0.05, 0.025, 22), (-0.26, 0.02, 14), (-0.48, 0.08, 13)),
}


def responses(side, u, v, a, height, lean):
    """Populate analytic boundary conditions from X5 link dimensions, in metres."""
    x = side * u
    a = side * a
    t = -side * lean
    dx, dy, dz = np.sin(t) * np.cos(a), np.sin(t) * np.sin(a), -np.cos(t)
    wx = x - 0.18652 * dx - side * 0.3
    wy = v - 0.18652 * dy + 0.45
    wz = height - 0.18652 * dz - 0.8655
    radius = np.hypot(wx, wy)
    base = np.arctan2(wy, wx) + np.arcsin(0.0005 / radius)
    p = np.arctan2(-dz, dx * np.cos(base) + dy * np.sin(base))
    q5 = np.arcsin(dx * np.sin(base) - dy * np.cos(base))
    q6 = np.arctan2(-side * np.sin(p) * np.sin(base - a), -side * np.cos(base - a) / np.cos(q5))
    d = np.sqrt(radius**2 - 0.0005**2) - 0.02 - 0.06775 * np.cos(p)
    h = wz + 0.06775 * np.sin(p)
    r = np.hypot(d, h)
    b, c = 0.264, np.hypot(0.245, 0.056)

    def bend(link, m):
        # Saturate the lattice at the workspace boundary.
        return np.arccos(np.clip((r * r + link * link - m * m) / (2 * r * link), -1, 1))

    q2 = np.pi - np.arctan2(h, d) - bend(b, c)
    q3 = np.pi - bend(b, c) - bend(c, b) - np.arctan2(0.056, 0.245)
    return np.stack([base - np.pi / 2, q2, q3, q2 - q3 - p, q5, q6], -1)


def coefficients(name):
    axes = [start + step * np.arange(n) for start, step, n in GRIDS[name]]
    u, v, a = np.meshgrid(*axes, indexing="ij")
    if name == "place":
        heights = [0.965, 0.889]
    else:
        z = 0.789 if name == "reach" else 0.785
        heights = [0.868, 0.811, z, z + 0.025, 0.9]
    # Two independent output heads avoid losing the 0.5 mm asymmetric wrist offset.
    blocks = []
    for side in [-1, 1]:
        if name == "reach":
            # A smooth increase near the border avoids a discontinuity in joint space.
            lean = 1.025 + 0.37 * np.clip((np.hypot(u - 0.3, v + 0.45) - 0.695) / 0.055, 0, 1) ** 2
        else:
            lean = 0.0
        blocks.append(np.concatenate([responses(side, u, v, a, h, lean) for h in heights], axis=-1))
    return np.concatenate(blocks, -1).reshape(u.size, -1).T.copy()


def transit():
    start, step, n = GRIDS["place"][2]
    a = start + step * np.arange(n)
    return np.concatenate(
        [responses(s, np.full(n, 0.04), np.full(n, -0.12), a, 0.965, 0.46) for s in [-1, 1]], axis=-1
    ).T.copy()
