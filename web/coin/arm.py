"""Closed-form X5 kinematics in the table frame. Distances in metres."""

from math import acos, asin, atan2, cos, hypot, pi, sin

import numpy as np


def solve(side, point, heading, tilt=0, flip=1, length=0.15757):
    if side not in (-1, 1):
        raise ValueError("expected side -1 or +1")
    # X approaches the target, Y is the pinch normal, Z faces the wrist camera.
    a = heading
    x = np.array([sin(tilt) * cos(a), sin(tilt) * sin(a), -cos(tilt)])
    y = np.array([-sin(a), cos(a), 0]) * flip
    wx, wy, wz = np.array(point) - (0.02895 + length) * x - [side * 0.3, -0.45, 0.8655]
    radius = hypot(wx, wy)
    if radius <= 0.0005:
        raise ValueError("wrist over base")
    base = atan2(wy, wx) + asin(0.0005 / radius)
    p = atan2(-x[2], x[0] * cos(base) + x[1] * sin(base))
    q5 = asin(x[0] * sin(base) - x[1] * cos(base))
    normal = [-sin(base), cos(base), 0]
    z = [sin(p) * cos(base), sin(p) * sin(base), cos(p)]
    q6 = atan2(y @ z, y @ normal / cos(q5))
    dx = radius * cos(asin(0.0005 / radius)) - 0.02 - 0.06775 * cos(p)
    dz = wz + 0.06775 * sin(p)
    r = hypot(dx, dz)
    upper, h = 0.264, hypot(0.245, 0.056)
    if not abs(upper - h) < r < upper + h:
        raise ValueError(f"out of reach {r:.5f}")
    angle = atan2(dz, dx)
    q2 = pi - angle - acos((r * r + upper * upper - h * h) / (2 * r * upper))
    q3 = angle - acos((r * r + h * h - upper * upper) / (2 * r * h)) + q2 - atan2(0.056, 0.245)
    return np.array([base - pi / 2, q2, q3, q2 - q3 - p, q5, q6])


def tip(pose, length=0.15757):
    w, x, y, z = pose[3:]
    return np.array(pose[:3]) + length * np.array([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (z * x - w * y)])


def action(q):
    result = {}
    for name, v in zip(("left", "right"), q):
        result[name + "_arm_joint_state"] = np.array(v[:6], dtype=np.float32)
        result[name + "_ee_joint_state"] = np.array(v[6:], dtype=np.float32)
    return result


def start(state):
    return np.stack([np.r_[state[k + "_arm_joint_state"], 1.0] for k in ["left", "right"]])


class Motion:
    def __init__(self, initial):
        self.home = initial
        self.q = initial.copy()
        self.path = []
        self.tags = {}

    def move(self, side, arm=None, grip=None, n=1, wait=0, tag=None):
        goal = self.q.copy()
        if arm is not None:
            goal[int(side > 0), :6] = arm
        if grip is not None:
            goal[int(side > 0), 6] = grip
        for i in range(1, n + 1):
            t = i / n
            self.path.append(self.q + (goal - self.q) * (t * t * (3 - 2 * t)))
        self.q = goal
        self.path.extend([goal] * wait)
        if tag:
            self.tags[len(self.path)] = tag

    def go(self, side, point, heading, tilt, flip, **kwargs):
        self.move(side, solve(side, point, heading, tilt, flip), **kwargs)
