"""Build the comparison page from archived outputs, verifying all videos and weights."""

import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np

from .analysis import MODELS, ROOT, behavior, feedback_audit
from .capture import LAYOUTS


def read(path):
    return json.loads(path.read_text())


def verify(path, cfg):
    for f, digest in cfg["sha256"].items():
        assert hashlib.sha256((path / f).read_bytes()).hexdigest() == digest


def link(source, target):
    if not target.exists():
        os.link(source, target)
    assert source.samefile(target)


def main():
    viewer = ROOT / "review"
    viewer.mkdir(exist_ok=True)
    data = dict(freeze=read(ROOT / "freeze.json"), diagnostics=read(ROOT / "diagnostics.json"), cases={}, metrics={})
    data["feedback"] = feedback_audit()
    link(ROOT / "freeze.json", viewer / "freeze.json")
    link(Path("web/static/han.ttf"), viewer / "han.ttf")
    for tag, model in {**MODELS, "dev": None}.items():
        path = ROOT / tag
        config = read(path / "config.json")
        if model:
            verify(Path("checkpoints") / model, config)
            if model in data["freeze"]["models"]:
                assert config == data["freeze"]["models"][model]
            data["metrics"][tag] = behavior(tag)
        rows = []
        for j in LAYOUTS if model else range(4):
            record = read(path / f"{j}.json")
            assert record["sha256"] == config["sha256"]["model.onnx"]
            assert record["seed"] == int(bool(model)) and record["layout_id"] == j and not record["unstable"]
            trace = np.load(path / f"{j}.npy")
            assert trace.shape == (record["steps"], 26 + config["memory"]) and np.isfinite(trace).all()
            video = path / f"{j}.mp4"
            cap = cv2.VideoCapture(str(video))
            assert cap.get(cv2.CAP_PROP_FPS) == 25
            count = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                assert frame.shape == (480, 960, 3)
                count += 1
            cap.release()
            assert count == record["steps"]
            clip = f"{tag}-{j}.mp4"
            link(video, viewer / clip)
            rows.append(dict(**record, clip=clip, grips=np.rint(1000 * trace[:, [18, 25]]).astype(int).tolist()))
        data["cases"][tag] = rows
        print(tag, len(rows), sum(row["success"] for row in rows), sum(row["score"] for row in rows))
    payload = json.dumps(data, allow_nan=False, separators=(",", ":"))
    (viewer / "results.json").write_text(payload)
    html = Path(__file__).with_name("page.html").read_text()
    (viewer / "index.html").write_text(html.replace("__REPORT__", payload))


if __name__ == "__main__":
    main()
