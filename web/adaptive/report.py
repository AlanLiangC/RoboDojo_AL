"""Audit paired simulator runs and build the self-contained review directory."""

import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "eval_result/Adaptive"
OUT = DATA / "review"


def link(src, name):
    dst = OUT / name
    if not dst.exists():
        dst.hardlink_to(src)
    if not dst.samefile(src):
        raise ValueError(f"Stale media link {dst}")


def read(folder, j, expected):
    directory = DATA / folder
    info = json.loads((directory / f"{j}.json").read_text())
    cfg = json.loads((directory / "config.json").read_text())
    assert cfg == expected, folder
    assert info["sha256"] == cfg["sha256"]["model.onnx"]
    assert info["layout_id"] == j and not info["unstable"]
    assert info["score"] in (0, 20, 100) and info["success"] == (info["score"] == 100)
    n = info["steps"]
    x = np.load(directory / f"{j}.npy", allow_pickle=False)
    assert x.shape == (n, 40 + cfg["memory"]) and np.isfinite(x).all()
    video = directory / f"{j}.mp4"
    cap = cv2.VideoCapture(str(video))
    try:
        assert [cap.get(k) for k in (3, 4, 5, 7)] == [960, 480, 25, n], video
        assert all(cap.grab() for _ in range(n)) and not cap.grab(), video
    finally:
        cap.release()
    filename = f"{Path(folder).name}-{j}.mp4"
    link(video, filename)
    retry = np.flatnonzero(x[:, 54] > 0.5) if cfg["memory"] == 29 else []
    info.update(
        video=filename,
        retry=int(retry[0]) if len(retry) else None,
        relay=bool(x[-1, 53] > 0.5),
        scan=bool(x[-1, 52] > 0.5),
        height=np.rint(1000 * (x[:, -12] - x[0, -12])).astype(int).tolist(),
        initial=x[0, -14:].tolist(),
    )
    return info


def stats(rows):
    return dict(
        n=len(rows),
        success=sum(r["success"] for r in rows),
        score=sum(r["score"] for r in rows) / len(rows),
        partial=sum(r["score"] == 20 for r in rows),
        retry=sum(r["retry"] is not None for r in rows),
    )


def collect():
    freeze = json.loads((DATA / "freeze.json").read_text())
    extra = json.loads((DATA / "extra.json").read_text())
    assert all(extra[k] == freeze[k] for k in ("model", "base"))
    protocol = json.loads((DATA / "protocol.json").read_text())
    cache = {}
    expected = {
        "devB": DATA / "weights/v1",
        "devC": DATA / "weights/v2",
        "devSoft": ROOT / "checkpoints/AdaptiveSoft",
        "devR": ROOT / "checkpoints/AdaptiveRetry",
        "fault": ROOT / "checkpoints/AdaptiveRetry",
    }
    configs = {k: json.loads((v / "config.json").read_text()) for k, v in expected.items()}
    configs.update({k: freeze["base"] for k in ("base", "dev", "extraG")})
    configs.update({k: freeze["model"] for k in ("final", "test", "repeat", "faultFinal", "extraA")})
    configs["off"] = extra["off"]

    def get(prefix, s, j):
        folder = prefix + str(s) if prefix.startswith(("dev", "extra", "off", "final")) else prefix
        if prefix == "retest":
            prefix = "repeat"
            folder = protocol["independent"] if j < 36 else "repeat"
        cfg = configs[prefix]
        if (folder, j) not in cache:
            cache[folder, j] = read(folder, j, cfg)
        r = cache[folder, j]
        assert r["seed"] == int(s)
        return r

    def group(name, title, left, right, layouts, a="G", b="A"):
        pairs = []
        for s, ids in layouts.items():
            for j in ids:
                before, after = get(left, s, j), get(right, s, j)
                p, q = np.array(before["initial"]), np.array(after["initial"])
                assert np.allclose(p[7:], q[7:], atol=1e-5), (name, s, j)
                distance = 1000 * np.linalg.norm(p[:3] - q[:3])
                angle = np.rad2deg(
                    2
                    * np.arccos(np.clip(abs(p[3:7] @ q[3:7]) / (np.linalg.norm(p[3:7]) * np.linalg.norm(q[3:7])), 0, 1))
                )
                pairs.append(dict(left=before, right=after, mm=round(float(distance), 3), deg=round(float(angle), 2)))
        wins = sum(p["right"]["success"] and not p["left"]["success"] for p in pairs)
        losses = sum(p["left"]["success"] and not p["right"]["success"] for p in pairs)
        return dict(
            id=name,
            title=title,
            a=a,
            b=b,
            pairs=pairs,
            wins=wins,
            losses=losses,
            left=stats([p["left"] for p in pairs]),
            right=stats([p["right"] for p in pairs]),
        )

    dev = freeze["dev"]
    sub = {"1": dev["1"]}
    groups = [
        group("test", "留出 · 首次评测", "base", "test", freeze["test"]),
        group("extra", "追加 · 新布局", "extraG", "extraA", extra["layouts"]),
        group("ablate", "追加 · 腕部修正对照", "off", "extraA", extra["layouts"], "A−Δ", "A"),
        group("final", "开发 · 最终版", "dev", "final", dev),
        group("reject", "开发 · 拒绝冲突", "dev", "devB", dev, b="A1"),
        group("local", "开发 · 局部修正", "dev", "devC", dev, b="A2"),
        group("soft", "子集 · 延长开爪", "dev", "devSoft", sub, b="A3"),
        group("retry", "开发 · 加入重试", "dev", "devR", dev, b="A4"),
        group("compare", "开发 · 重试版本对比", "devR", "final", dev, "A4", "A"),
        group("fault", "干预 · 延迟闭爪", "fault", "faultFinal", sub, "A4", "A"),
        group("retest", "复测 · A 的一致性", "test", "retest", freeze["test"], "A 首次", "A 复测"),
        group("repeat", "复测 · 同进程", "base", "repeat", {"2": [36, 37, 38, 39]}),
    ]
    audit = json.loads((DATA / "audit.json").read_text())
    return dict(
        freeze=freeze,
        extra=extra,
        protocol=protocol,
        audit=audit,
        groups=groups,
    )


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    obj = collect()
    for g in obj["groups"]:
        print(g["id"], g["left"], g["right"], g["wins"], g["losses"], max(p["deg"] for p in g["pairs"]))
    data = json.dumps(obj, allow_nan=False, ensure_ascii=False, separators=(",", ":"))
    (OUT / "results.json").write_text(data)
    for name in ("han.ttf", "OFL.txt"):
        link(ROOT / "web/static" / name, name)
    template = Path(__file__).with_name("page.html")
    (OUT / "index.html").write_text(template.read_text().replace("__DATA__", data.replace("</", "<\\/")))


if __name__ == "__main__":
    main()
