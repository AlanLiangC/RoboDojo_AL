"""Verify the archived experiment and assemble its offline viewer."""

import base64
import json
import os
from pathlib import Path

import cv2
import numpy as np

d = Path(__file__).parent


def main():
    root = Path("eval_result/BlackBox")
    out = root / "review"
    out.mkdir(exist_ok=True)

    def read(path):
        return json.loads(path.read_text())

    def link(f, target):
        if not target.exists():
            os.link(f, target)
        assert f.samefile(target)

    frozen = read(root / "freeze.json")
    assert read(Path("checkpoints/BlackBox/config.json")) == frozen["model"]

    def inspect(tag, j):
        f = root / tag
        data = read(f / f"{j}.json")
        manifest = read(f / "config.json")
        assert manifest["sha256"]["model.onnx"] == data["sha256"]
        if tag in ("final", "test"):
            assert frozen["model"] == manifest
        assert data["layout_id"] == j and not data["unstable"]
        assert data["seed"] == (2 if tag == "test" else 0)
        n = data["steps"]
        traces = np.load(f / f"{j}.npy")
        assert traces.shape == (n, 538) and np.isfinite(traces).all()
        video = f / f"{j}.mp4"
        cap = cv2.VideoCapture(str(video))
        assert cap.get(5) == 25
        frames = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            assert frame.shape == (480, 960, 3)
            frames += 1
        cap.release()
        assert frames == n
        link(video, out / f"{tag}-{j}.mp4")
        # Discrete time, 512 signed activations represented at 8 bit precision.
        h = traces[:, 26:]
        assert abs(h).max() <= 1.000001
        return dict(**data, tag=tag, clip=f"{tag}-{j}.mp4", frames=frames), dict(
            grip=np.round(1000 * traces[:, [18, 25]]).astype(int).tolist(),
            heat=np.rint(h * 127).astype(np.int8).T.tolist(),
        )

    cases = []
    timeline = []
    for tag in ("test", "base", "local", "final"):
        for j in range(12, 20) if tag == "test" else range(4):
            rec, trace = inspect(tag, j)
            cases.append(rec)
            timeline.append(trace)
    for k in ("analysis", "freeze", "cross", "sham", "reversed"):
        link(root / f"{k}.json", out / f"{k}.json")
    link(Path("web/static/han.ttf"), out / "han.ttf")
    for j in range(12, 20):
        for name in ("repeat", "coin0", "vertical_coin_stand", "piggy_bank"):
            with np.load(root / "probes" / f"counter_{j}_{name}.npz") as data:
                assert cv2.imwrite(str(out / f"{j}-{name}.png"), data["rgb"][:, :, ::-1])
    analysis = read(root / "analysis.json")
    jaws = np.stack([np.load(root / "test" / f"{j}.npy")[:, [18, 25]] for j in range(12, 20)])
    delta = jaws[:, :, 0] - jaws[:, :, 1]
    corr = np.corrcoef(delta)
    report = dict(
        mean_grip_correlation=float(corr[np.triu_indices(len(corr), k=1)].mean()),
        cases=cases,
        cross=read(root / "cross.json"),
        reversed=read(root / "reversed.json"),
        sham=read(root / "sham.json"),
        statistics=analysis,
        web_check=read(Path("eval_result/web/cc98a633a45a4397/1.json")),
    )
    (out / "results.json").write_text(json.dumps(report, indent=2))
    html = (d / "page.html").read_text().replace("__REPORT__", json.dumps(report))
    for t in timeline:
        t["heat"] = base64.b64encode(np.array(t["heat"], np.int8).tobytes()).decode()
    html = html.replace("__DATA__", json.dumps(timeline, separators=(",", ":")))
    (out / "index.html").write_text(html)
    print("clips", len(cases), "success", sum(c["success"] for c in cases), "scores", [r["score"] for r in cases])


if __name__ == "__main__":
    main()
