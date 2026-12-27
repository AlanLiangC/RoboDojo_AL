"""Rebuild the pinned public checkpoint index. This is never run by HTTP requests."""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
from urllib.parse import quote

import httpx

REVISION = "7289160159f99f9a65d3dc56921b053e14676326"
REPO = "RoboDojo-Benchmark/RoboDojo"
BASE = f"https://huggingface.co/api/datasets/{REPO}/tree/{REVISION}/ckpt/RoboDojo"
PROCESSORS = {
    "2toINF/X-VLA-Pt": "c1c4a64a7e03ac5b95c468bf1578f3d03651b53b",
    "HuggingFaceTB/SmolVLM2-500M-Video-Instruct": "4cde9d208e19519c36917aa170fffc7e381aa0ad",
}


def rows(url):
    while url:
        response = httpx.get(url, trust_env=False, proxy=os.getenv("https_proxy"), follow_redirects=True, timeout=60)
        response.raise_for_status()
        yield from response.json()
        url = response.links.get("next", {}).get("url")


def files(entries):
    result = []
    for entry in entries:
        if entry["type"] != "file":
            continue
        name = entry["path"].split("/", 3)[-1]
        if "/training_state/" in name or name.endswith((".DS_Store", ".sh", ".py")):
            continue
        result.append([name, entry["size"], entry.get("lfs", entry)["oid"]])
    return result


def processor(data):
    return [
        [f["rfilename"], f["size"], f.get("lfs", {}).get("sha256", f["blobId"])]
        for f in data["siblings"]
        if "/" not in f["rfilename"] and f["rfilename"].endswith((".json", ".txt"))
    ]


def write(weights, extras):
    index = dict(revision=REVISION, repo=REPO, weights=weights, processors=extras)
    Path(__file__).with_name("weights.json").write_text(
        json.dumps(index, separators=(",", ":")).replace("],[", "],\n[") + "\n"
    )


if __name__ == "__main__":
    names = [entry["path"].split("/")[-1] for entry in rows(BASE) if entry["type"] == "directory"]

    def get(name):
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
            raise ValueError(name)
        return files(rows(f"{BASE}/{quote(name)}?recursive=true"))

    with ThreadPoolExecutor(4) as pool:
        weights = dict(zip(names, pool.map(get, names), strict=True))
    extras = {}
    for repo, revision in PROCESSORS.items():
        data = (
            httpx.get(
                f"https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true",
                trust_env=False,
                proxy=os.getenv("https_proxy"),
                timeout=60,
            )
            .raise_for_status()
            .json()
        )
        extras[repo] = dict(revision=revision, files=processor(data))
    write(weights, extras)
