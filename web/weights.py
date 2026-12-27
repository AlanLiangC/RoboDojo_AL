"""Project-local policy registry. Only the pinned manifest supplies remote paths."""

from functools import lru_cache
from pathlib import Path
import re
from urllib.parse import quote

from web import vpp2_assets
from web.common import ROOT, RUNTIME, read

INDEX = read(Path(__file__).with_name("weights.json"))
REVISION = INDEX["revision"]
SHARED = ROOT / "checkpoints/RoboDojo"
CACHE = ROOT / "checkpoints/downloads" / REVISION
BASE = ROOT / "checkpoints/shared"
# Web key -> XPolicyLab adapter and dedicated inference environment.
ADAPTERS = {
    "act": ("ACT", "twin"),
    "chunk": ("ACT", "twin"),
    "smolvla": ("SmolVLA", "vla"),
    "xvla": ("X_VLA", "xvla"),
    "vpp2": ("VPP2", "vpp2"),
    "fastwam": ("FastWAM", "vla"),
    "zero": ("demo_policy", "twin"),
}
KEYS = {v[0]: k for k, v in ADAPTERS.items() if k != "chunk"}
PROCESSORS = {"SmolVLA": "HuggingFaceTB/SmolVLM2-500M-Video-Instruct", "X_VLA": "2toINF/X-VLA-Pt"}
WAN = BASE / "Wan-AI/Wan2.2-TI2V-5B"


def family(key):
    return ADAPTERS[key][0] if key in ADAPTERS else key


def usable(key):
    if key not in ADAPTERS:
        return False
    if key == "vpp2" and not (ROOT / "XPolicyLab/policy/VPP2/upstream/src/vpp2/policy.py").is_file():
        return False
    if key == "fastwam" and not all(
        (WAN / f).is_file()
        for f in ("models_t5_umt5-xxl-enc-bf16.pth", "Wan2.2_VAE.pth", "google/umt5-xxl/tokenizer_config.json")
    ):
        return False
    return (RUNTIME / ADAPTERS[key][1] / "bin/python").is_file()


@lru_cache(maxsize=256)
def selected(name, task, seed):
    if name == "VPP2":
        # The archive suffix is not an evaluation seed. This is one joint checkpoint.
        return vpp2_assets.FILES if seed in range(3) else []
    rows = INDEX["weights"][name]
    task = task.removesuffix("_random")
    if name == "ACT":
        prefix = f"act-RoboDojo-{task}/arx_x5-100-joint/"
        return [
            r for r in rows if r[0] in (prefix + "dataset_stats.pkl", prefix + f"policy_epoch_6000_seed_{seed}.ckpt")
        ]
    if name == "SmolVLA":
        return [r for r in rows if r[0].startswith(f"RoboDojo-{task}-arx_x5-100-joint-{seed}/")]
    if any(re.search(r"arx_x5-(?:ee|joint)-\d+/", r[0]) for r in rows):
        return [r for r in rows if re.search(rf"arx_x5-(?:ee|joint)-{seed}/", r[0])]
    return rows if seed == 0 else []


def compatible(name, task, seed):
    rows = selected(name, task, seed)
    if name == "ACT":
        return len(rows) == 2
    if name == "SmolVLA":
        return any(r[0].endswith("/model.safetensors") for r in rows)
    return bool(rows)


def processor(name):
    repo = PROCESSORS[name]
    entry = INDEX["processors"][repo]
    return BASE / repo.split("/")[-1], f"https://huggingface.co/{repo}/resolve/{entry['revision']}/", entry["files"]


def present(base, rows):
    if not rows or not base.is_dir():
        return False
    try:
        return all((base / name).stat().st_size == size for name, size, _ in rows)
    except FileNotFoundError:
        return False


def source(name, rows):
    if name == "VPP2":
        return "remote" if vpp2_assets.remaining() else "project"
    for location, base in (("project", CACHE), ("shared", SHARED)):
        if present(base / name, rows):
            return location
    return "remote"


def root_for(name, cfg):
    if name == "VPP2":
        return vpp2_assets.BASE
    rows = selected(name, cfg["task"], cfg["seed"])
    return (CACHE if present(CACHE / name, rows) else SHARED) / name


def policies(task, seed):
    result = []
    for name in INDEX["weights"]:
        key = KEYS.get(name, name)
        seeds = [i for i in range(3) if compatible(name, task, i)]
        chosen = seed if seed in seeds else (seeds or [0])[0]
        rows = selected(name, task, chosen)
        location = source(name, rows) if seeds else "unavailable"
        proc_ready = True
        extra = 0
        if name in PROCESSORS:
            base, _, parts = processor(name)
            proc_ready = present(base, parts)
            if not proc_ready:
                extra = sum(r[1] for r in parts)
        size = sum(r[1] for r in rows)
        if name == "VPP2":
            result.append(
                dict(
                    id=key,
                    name=name,
                    seeds=seeds,
                    seed=chosen,
                    source=location,
                    bytes=size,
                    missing=vpp2_assets.remaining(),
                    runnable=usable(key),
                    integrated=True,
                    action="ee",
                    url=vpp2_assets.REPO,
                    release=vpp2_assets.BUNDLE,
                    officialSeed=vpp2_assets.INFERENCE["seed"],
                )
            )
            continue
        result.append(
            dict(
                id=key,
                name=name,
                seeds=seeds,
                seed=chosen,
                source=location,
                bytes=size,
                missing=(size if location == "remote" else 0) + extra,
                runnable=usable(key) and bool(seeds),
                integrated=key in ADAPTERS,
                action="ee" if any("arx_x5-ee" in r[0] for r in rows) else "joint" if key in ADAPTERS else None,
                url=f"https://huggingface.co/datasets/{INDEX['repo']}/tree/{REVISION}/ckpt/RoboDojo/{quote(name)}",
            )
        )
    return result
