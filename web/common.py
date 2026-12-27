"""File protocol between the HTTP process and isolated simulator processes."""

import json
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / ".runtime"
TWIN = RUNTIME / "RoboTwin"
COIN_POLICIES = {
    "dojonet": "DojoNet",
    "dojonetg": "DojoNetG",
    "coinik": "CoinIK",
    "blackbox": "BlackBox",
    "coupled": "Coupled",
    "adaptive": "Adaptive",
}
RUNS = ROOT / "eval_result" / "web"


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def read(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def progress(folder, stage, **values):
    save(folder / "progress.json", dict(stage=stage, **values))


def command():
    folder = Path(os.environ["EVAL_WEB_DIR"])
    return folder, read(folder / "config.json")


class CameraFeed:
    """Record RGB camera triplets, sampling only the preview at wall-clock speed."""

    def __init__(self, folder, episode, fps):
        self.folder = folder
        self.episode = episode
        self.latest = 0
        self.writer = None
        self.fps = fps

    def show(self, images, step, limit, unit="动作"):
        import cv2
        import numpy as np

        from utils.save_file import VideoStreamWriter

        head, left, right = [np.ascontiguousarray(frame[:, :, :3]) for frame in images]
        wrists = np.vstack([cv2.resize(img, (320, 240), interpolation=cv2.INTER_AREA) for img in (left, right)])
        frame = np.hstack((cv2.resize(head, (640, 480)), wrists))
        if self.writer is None:
            self.writer = VideoStreamWriter(str(self.folder / "recording.mp4"), 480, 960, 3, fps=self.fps)
        self.writer.append(frame)
        now = time.monotonic()
        if now - self.latest > 0.2 or step == limit:
            tmp = self.folder / "preview.jpg"
            if not cv2.imwrite(str(tmp), frame[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85]):
                raise OSError("Cannot write preview")
            tmp.replace(self.folder / "live.jpg")
            progress(
                self.folder,
                "仿真中",
                episode=self.episode,
                step=int(step),
                limit=limit,
                unit=unit,
                frame=time.time_ns(),
            )
            self.latest = now

    def finish(self, **result):
        if not self.writer:
            raise RuntimeError("No camera frames recorded")
        self.writer.close(announce=False)
        (self.folder / "recording.mp4").replace(self.folder / f"{self.episode}.mp4")
        save(self.folder / f"{self.episode}.json", result)
