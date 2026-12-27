"""Download a pinned subset of public weights to the project, never to the dataset mount."""

import hashlib
import os
import shutil
import ssl
import time
from urllib.parse import quote

import httpx

from web.common import RUNTIME, command, progress, save
from web.weights import CACHE, INDEX, PROCESSORS, REVISION, SHARED, family, present, processor, selected


def verified(path, size, digest):
    if path.stat().st_size != size:
        return False
    # HF stores large objects with SHA256 and ordinary files as Git blobs.
    check = hashlib.sha256() if len(digest) == 64 else hashlib.sha1(f"blob {size}\0".encode())
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            check.update(block)
    return check.hexdigest() == digest


def transfer(client, url, target, size, digest, report):
    target.parent.mkdir(exist_ok=True, parents=True)
    part = target.with_name(target.name + ".part")
    if target.is_symlink() or part.is_symlink():
        raise ValueError("下载路径不能是链接")
    if target.exists() and verified(target, size, digest):
        report(size, "已校验")
        return 0
    transferred = 0
    part.touch()
    errors = 0
    while part.stat().st_size < size:
        start = part.stat().st_size
        headers = {"Accept-Encoding": "identity"}
        if size > 16 << 20 or start:
            headers["Range"] = f"bytes={start}-{min(start + (32 << 20), size) - 1}"
        try:
            with client.stream("GET", url, headers=headers) as response:
                response.raise_for_status()
                if response.status_code == 206:
                    span = response.headers.get("content-range", "")
                    if not span.startswith(f"bytes {start}-") or not span.endswith(f"/{size}"):
                        raise ValueError("下载分段与官方清单不一致")
                elif start:
                    part.write_bytes(b"")
                with part.open("ab") as stream:
                    for data in response.iter_bytes(512 << 10):
                        if stream.tell() + len(data) > size:
                            raise ValueError("文件超过清单大小")
                        stream.write(data)
                        transferred += len(data)
                        report(stream.tell(), "下载中")
            if part.stat().st_size <= start:
                raise OSError("下载未返回数据")
            errors = 0
        except (httpx.HTTPError, OSError) as exc:
            errors += 1
            if errors >= 5:
                raise RuntimeError(f"{target.name} 下载失败，已保留进度。请检查网络后重试") from None
            print(type(exc).__name__, target.name, "重试", errors)
            report(part.stat().st_size, "网络重试")
            time.sleep(2**errors)
    report(size, "校验中")
    if not verified(part, size, digest):
        part.unlink()
        raise ValueError(f"{target.name} 校验失败，请重新下载")
    part.replace(target)
    return transferred


def link_processor(name):
    if name != "SmolVLA":
        return
    repo = PROCESSORS[name]
    rev = INDEX["processors"][repo]["revision"]
    hub = RUNTIME / "cache/hf/hub" / ("models--" + repo.replace("/", "--"))
    (hub / "refs").mkdir(exist_ok=True, parents=True)
    (hub / "snapshots").mkdir(exist_ok=True)
    link = hub / "snapshots" / rev
    if not link.exists():
        link.symlink_to(processor(name)[0], target_is_directory=True)
    (hub / "refs/main").write_text(rev)


def prepare(folder, cfg):
    name = family(cfg["policy"])
    if name == "VPP2":
        from web.vpp2_assets import prepare as prepare_vpp2

        return prepare_vpp2(folder, cfg)
    rows = selected(name, cfg["task"], cfg["seed"])
    if not rows:
        raise ValueError("此配置没有匹配的权重")
    batches = []
    base = CACHE / name
    if not present(base, rows) and (cfg.get("fetch") or not present(SHARED / name, rows)):
        batches.append(
            (base, f"https://huggingface.co/datasets/{INDEX['repo']}/resolve/{REVISION}/ckpt/RoboDojo/{name}/", rows)
        )
    if name in PROCESSORS:
        path, url, parts = processor(name)
        if not present(path, parts):
            batches.append((path, url, parts))
    total = sum(size for _, _, files in batches for _, size, _ in files)
    done = transferred = 0
    if total:
        # Check every destination before creating any files or following parent links.
        required = total
        for directory, _, files in batches:
            for rel, size, _ in files:
                target = directory / rel
                if not target.is_relative_to(directory) or target.resolve() != target:
                    raise ValueError("下载路径超出项目权重目录或包含软链接")
                part = target.with_name(target.name + ".part")
                if part.is_symlink():
                    raise ValueError("下载路径不能是链接")
                if target.is_file() and target.stat().st_size == size:
                    required -= size
                elif part.is_file():
                    required -= min(size, part.stat().st_size)
        CACHE.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(CACHE).free < required:
            raise OSError("项目可用空间不足")
        with httpx.Client(
            trust_env=False,
            proxy=os.getenv("https_proxy") or os.getenv("HTTPS_PROXY"),
            follow_redirects=True,
            timeout=45,
            verify=ssl.create_default_context(),
        ) as client:
            for directory, url, files in batches:
                for rel, size, digest in files:
                    target = directory / rel
                    print("Fetching", rel, size)
                    last = 0

                    def report(position, stage):
                        nonlocal last
                        now = time.monotonic()
                        if now - last > 0.25 or stage != "下载中":
                            progress(folder, stage, received=done + position, total=total, file=rel)
                            last = now

                    report(0, "连接 Hugging Face")
                    transferred += transfer(client, url + quote(rel), target, size, digest, report)
                    done += size
    link_processor(name)
    local = present(base, rows)
    result = dict(
        name=name,
        revision=REVISION,
        source="project" if local else "shared",
        files=len(rows),
        bytes=sum(size for _, size, _ in rows),
        downloadBytes=transferred,
        path=str(base if local else SHARED / name),
    )
    save(folder / "weights.json", result)
    progress(folder, "权重已就绪", received=done, total=total)
    print("Ready", result)


if __name__ == "__main__":
    prepare(*command())
