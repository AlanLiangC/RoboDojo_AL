"""Table-plane projections from the configured head camera."""

import cv2
import numpy as np


def plane(uv, z):
    u, v = np.asarray(uv).T
    c = np.sqrt(0.75)
    f = 6400 / 22.212
    y = (239.5 - v) / f
    d = (1.308 - z) / (c - y * 0.5)
    return np.stack(((u - 319.5) / f * d, (0.5 + c * y) * d - 0.41), axis=-1)


def line(points, z):
    xy = plane(points, z)
    vec = np.linalg.eigh(np.cov(xy.T))[1][:, -1]
    xy0 = xy.mean(0)
    if vec[0] < 0:
        vec = -vec
    return xy0, np.arctan2(vec[1], vec[0])


def slot(image):
    # Look for the dark slot in a bright body. Specular lighting can wash out
    # the slot, so retry with a higher threshold only if the dark mask failed.
    for cutoff in (80, 165):
        pixels = (image.max(axis=-1) < cutoff).astype("uint8")
        pixels[:224] = 0
        if cutoff > 80:
            # Split a thin opening from an adjacent dark gripper.
            thick = cv2.morphologyEx(pixels, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
            pixels[cv2.dilate(thick, np.ones((5, 3), np.uint8)) > 0] = 0
        n, ids, stats, centers = cv2.connectedComponentsWithStats(pixels)
        for i, (x, y, w, h, area) in enumerate(stats[1:], 1):
            if 14 <= w <= 30 and h < 14 and 20 <= area <= 105 and 226 < y < 267:
                x, y = centers[i].astype(int)
                if not (65 < x < 170 or 470 < x < 575):
                    continue
                if image[y - 9 : y + 10, x - 14 : x + 15, 0].mean() < 165:
                    continue
                return line(np.argwhere(ids == i)[:, ::-1], 0.8755)
    raise ValueError("slot not visible")


def gold(image):
    h, s, v = cv2.split(cv2.cvtColor(image, cv2.COLOR_RGB2HSV))
    mask = (h >= 16) & (h <= 34) & (s > 100) & (v > 80)
    mask[:185] = False
    mask[295:] = False
    mask[:, :75] = False
    mask[:, 565:] = False
    return mask


def coin(image):
    mask = gold(image)
    n, ids, stats, centers = cv2.connectedComponentsWithStats(
        cv2.dilate(mask.astype("uint8"), np.ones((5, 5), "uint8"))
    )
    best = -1
    for i in range(1, n):
        _, _, w, h, area = stats[i]
        if not (7 <= w <= 30 and 5 <= h <= 26):
            continue
        pts = np.argwhere((ids == i) & mask)[:, ::-1]
        if len(pts) < 4:
            continue
        xy, a = line(pts, 0.785)
        score = len(pts) - max(0, abs(a) - 0.6) * 20
        if score > best:
            best = score
            result = xy, a
    if best < 0:
        raise ValueError("coin not visible")
    return result


def wrist(obs, side, mask_fn, height):
    """Backproject a wrist feature to a horizontal plane using measured link6."""
    name = "right" if side > 0 else "left"
    img = obs["vision"]["cam_" + name + "_wrist"]["color"][:, :, :3]
    pose = obs["state"][name + "_ee_pose"]
    w, x, y, z = np.asarray(pose[3:], float)
    forward = np.array([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)])
    normal = np.array([2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)])
    up = np.cross(forward, normal)
    origin = pose[:3] + 0.0848 * forward + 0.0509 * up
    mask = mask_fn(img)
    if mask is None or mask.sum() < 45:
        return None
    v, u = np.nonzero(mask)
    f = 640 * 13 / 20.955
    rays = (
        (np.sqrt(0.75) * forward - 0.5 * up)
        - np.outer((u - 319.5) / f, normal)
        + np.outer((239.5 - v) / f, 0.5 * forward + np.sqrt(0.75) * up)
    )
    points = (origin + (height - origin[2]) / rays[:, 2, None] * rays)[:, :2]
    axis = np.linalg.eigh(np.cov(points.T))[1][:, -1]
    if axis[0] < 0:
        axis = -axis
    return np.r_[points.mean(0), np.arctan2(axis[1], axis[0])]


def rim(image):
    h, s, v = cv2.split(cv2.cvtColor(image, cv2.COLOR_RGB2HSV))
    mask = (h >= 15) & (h < 35) & (s > 120) & (v > 85)
    u = np.arange(640)
    v = np.arange(480)[:, None]
    return mask & (abs(u - 320) < 50) & (abs(v - 264) < 114)


def opening(image):
    dark = (image.max(2) < 105).astype("uint8")
    n, ids, stats, centers = cv2.connectedComponentsWithStats(dark)
    for i, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if 70 <= h <= 105 and w < 35 and abs(centers[i, 0] - 320) < 42 and 110 < centers[i, 1] < 195:
            return ids == i
