"""Hand-set phase policy for deposit_coin. No simulation handles or layout IDs."""

import json
from pathlib import Path

import numpy as np

from .arm import Motion, action, solve, start
from .vision import coin, opening, rim, slot, wrist

WEIGHTS = Path(__file__).with_name("weights.json")


def parameters():
    return {k: np.asarray(v, np.float32) for k, v in json.loads(WEIGHTS.read_text()).items()}


def detect(obs, w):
    image = obs["vision"]["cam_head"]["color"][:, :, :3]
    xy, a = coin(image)
    c = w["coin_calibration"] @ np.r_[xy, a, 1]
    xy, a = slot(image)
    b = w["slot_calibration"] @ np.r_[xy, a, 1]
    return c, b


def plan(obs, w, targets=None):
    c, b = detect(obs, w) if targets is None else targets
    side = 1 if b[0] > 0 else -1
    distance = np.linalg.norm(c[:2] - [0.3 * side, -0.45])
    near, far, lean, max_lean = w["reach"]
    cross = int(distance > near)
    flip = -side
    z, closed, wide = w["grasp"][cross]
    tilt = 0.0
    if cross:
        # Check the entire pickup before moving. At long reach the lift
        # can be outside the workspace even when the grasp itself fits.
        for angle in np.linspace(lean if distance < far else max_lean, np.deg2rad(85), 6):
            tilt = -side * angle
            try:
                for depth in (z, w["knots"][0, 0], w["knots"][5, 0]):
                    solve(side, [*c[:2], depth], c[2], tilt, flip)
            except ValueError:
                continue
            break
        else:
            raise ValueError("pickup outside arm workspace")
    offset, release = w["transfer"][cross]
    target = b[:2].copy()
    target[0] -= side * offset
    m = Motion(start(obs["state"]))
    print("CoinIK", c, b, "arm", side, "reach", distance, "tilt", tilt, flush=True)
    seq = iter(w["knots"])

    def phase(tag):
        value, n, wait = next(seq)
        return value, dict(n=int(n), wait=int(wait), tag=tag)

    for tag in ["above", "near", "down", "close", "lift", "up"]:
        h, kw = phase(tag)
        if tag == "close":
            m.move(side, grip=closed, **kw)
        else:
            m.go(
                side,
                [*c[:2], h if h > 0.5 else z + h],
                c[2],
                tilt,
                flip,
                grip=wide if tag in ["above", "near", "down"] else closed,
                **kw,
            )
    h, kw = phase("mid")
    x, y, t = w["midpoint"]
    mid = [side * x, y] if cross else (c[:2] + target) / 2
    m.go(side, [*mid, h], b[2], -side * t if cross else 0, flip, **kw)
    for tag in ["over", "at", "out", "back", "home"]:
        h, kw = phase(tag)
        if tag == "out":
            m.move(side, grip=h, **kw)
        elif tag == "at" and not cross:
            # Descend along the slot normal without the lateral arc from joint interpolation.
            high = w["knots"][7, 0]
            for k in range(1, kw["n"] + 1):
                t = k / kw["n"]
                depth = high + (release - high) * t * t * (3 - 2 * t)
                m.go(side, [*target, depth], b[2], 0, flip)
            m.move(side, n=kw["wait"], tag=tag)
        elif tag == "home":
            m.move(side, m.home[int(side > 0), :6], grip=h, **kw)
        else:
            m.go(side, [*target, h or release], b[2], 0, flip, grip=1 if tag == "back" else closed, **kw)
    m.side = side
    m.cross = cross
    m.tilt = tilt
    m.targets = c, b
    return m


class Model:
    def __init__(self):
        self.w = parameters()
        print("CoinIK scalar weights", sum(v.size for v in self.w.values()))
        self.reset()

    def reset(self):
        self.obs = None
        self.initial = None
        self.motion = None
        self.index = 0
        self.retries = 0

    def update_obs(self, obs):
        self.obs = obs

    def refine(self, phase):
        m = self.motion
        side = m.side
        c, b = m.targets
        z_pick, z_slot, shift, slot_bias = self.w["servo"]
        if phase == "near":
            pos = wrist(self.obs, side, rim, z_pick)
            if pos is None or np.linalg.norm(pos[:2] - c[:2]) > 0.012 or abs(pos[2]) > 0.7:
                return
            if m.cross:
                if abs(pos[2] - c[2]) < 0.055:
                    return
                # A steep approach foreshortens the visible rim. Retain the head estimate along its tangent.
                axis = np.array([-np.sin(pos[2]), np.cos(pos[2])])
                c = np.r_[c[:2] + axis * (axis @ (pos[:2] - c[:2])), pos[2]]
            else:
                c = pos.copy()
                c[0] += side * shift
        elif phase == "over" and not m.cross:
            pos = wrist(self.obs, side, opening, z_slot)
            if pos is None or np.linalg.norm(pos[:2] - b[:2]) > 0.008 or abs(pos[2]) > 0.38:
                return
            b = pos.copy()
            b[1] += slot_bias
        else:
            return
        try:
            candidate = plan(self.initial, self.w, (c, b))
        except ValueError:
            return
        if candidate.cross == m.cross and abs(candidate.tilt - m.tilt) < 0.1:
            # Blend the correction in joint space over the remaining approach.
            if phase == "near":
                delta = m.path[self.index - 1] - candidate.path[self.index - 1]
                for j in range(8):
                    candidate.path[self.index + j] = candidate.path[self.index + j] + delta * (1 - (j + 1) / 8)
            self.motion = candidate

    def get_action(self):
        if self.motion is None:
            self.initial = self.obs
            try:
                self.motion = plan(self.obs, self.w)
            except ValueError as exc:
                # Wait briefly for the renderer after a reset. The nominal path
                # reaches the task's home tolerance about nine frames early.
                if self.retries < 5:
                    self.retries += 1
                    print(f"CoinIK acquisition {self.retries}: {exc}", flush=True)
                    return [action(start(self.obs["state"]))]
                print(f"CoinIK cannot construct a reachable trajectory: {exc}", flush=True)
                self.motion = Motion(start(self.obs["state"]))
                self.motion.path = [self.motion.home]
        phase = self.motion.tags.get(self.index)
        if phase in ("near", "over"):
            self.refine(phase)
        self.index += 1
        return [action(self.motion.path[min(self.index, len(self.motion.path)) - 1])]
