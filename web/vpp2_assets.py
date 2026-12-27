"""One official checkpoint bundle shared by all RoboDojo evaluation seeds."""

import hashlib
import os
import subprocess
import time

from web.common import ROOT, progress, read, save

BASE = ROOT / "checkpoints/VPP2/official"
BUNDLE = "joint2b_s100000"
WAN = "Wan2.1-I2V-14B-480P"
REPO = "https://www.modelscope.cn/models/haodong123/VPP2"
SCRIPT = ROOT / "scripts/download_vpp2.sh"
INFERENCE = dict(steps=10, shift=1, horizon=32, replan=24, history_stride=25, seed=1)


def inventory():
    rows = []
    for line in (ROOT / "scripts/vpp2_eval.tsv").read_text().splitlines():
        size, digest, path = line.split()
        rows.append((path.removeprefix("checkpoints/"), int(size), digest))
    return rows


FILES = inventory()
TOTAL = sum(size for _, size, _ in FILES)


def pending(partial=False):
    for name, size, _ in FILES:
        target = BASE / name
        # The downloader can rename .part to its final path during polling.
        have = 0
        if partial:
            try:
                have = target.with_name(target.name + ".part").stat().st_size
            except FileNotFoundError:
                pass
        if not target.is_file() or target.stat().st_size != size:
            yield target, max(0, size - have)


def remaining(partial=False):
    return sum(size for _, size in pending(partial))


def validate():
    manifest = BASE / BUNDLE / "manifest.json"
    expected = next(digest for name, _, digest in FILES if name == f"{BUNDLE}/manifest.json")
    if remaining() or hashlib.sha256(manifest.read_bytes()).hexdigest() != expected:
        raise ValueError("VPP2 评测包缺失或清单不匹配，请运行 bash scripts/download_vpp2.sh --verify")
    data = read(manifest)
    if data["step"] != 100000 or data["inference"] != INFERENCE:
        raise ValueError("Expected VPP2 joint2b_s100000 with official inference settings")
    return data


def prepare(folder, cfg):
    missing = dict(pending(partial=True))
    transferred = 0
    if missing:
        initial = sum(missing.values())
        progress(folder, "核对 VPP2 本地文件", received=TOTAL - initial, total=TOTAL)
        # Reuse the direct, hash-checked CLI. Its children share the job's process group.
        with subprocess.Popen(["bash", str(SCRIPT)], cwd=ROOT) as child:
            while child.poll() is None:
                left = remaining(partial=True)
                progress(folder, "ModelScope · 下载与校验", received=TOTAL - left, total=TOTAL)
                time.sleep(1)
            if child.returncode:
                raise RuntimeError("VPP2 文件准备失败，请检查下载日志")
        transferred = sum(size for target, size in missing.items() if not target.is_symlink())
    data = validate()
    result = dict(
        name="VPP2",
        revision=BUNDLE,
        source="project",
        files=len(FILES),
        bytes=TOTAL,
        downloadBytes=transferred,
        path=str(BASE),
        step=data["step"],
        officialSeed=INFERENCE["seed"],
        inference=dict(INFERENCE, seed=cfg["seed"]),
        action="ee",
        actionDim=16,
        placement=os.getenv("VPP2_PLACEMENT", "streamed"),
    )
    save(folder / "weights.json", result)
    progress(folder, "VPP2 权重已就绪")
    print("Ready", result)
