"""Read the independent local WAM manifests. No automatic downloads or HTTP file paths."""

from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path

from web.common import ROOT, RUNTIME, SGR_ROOT, save

MODES = {
    "sgr_general": ("joint", "rank"),
    "sgr_general_first": ("joint", "first"),
    "sgr_bc": ("bc", "first"),
}


def directory(mode):
    env_var, default = ("SGR_WAM_CHECKPOINT", "general") if mode == "joint" else ("SGR_BC_CHECKPOINT", "bc")
    return Path(os.environ.get(env_var, SGR_ROOT / "checkpoints" / default)).resolve()


@lru_cache(maxsize=8)
def _signature(path, mtime, size, inode):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest(mode):
    folder = directory(mode)
    try:
        data = json.loads((folder / "policy.json").read_text())
        path = folder / "policy.safetensors"
        stat = path.stat()
        if (
            data["format"] == "sgr-independent-v1"
            and data["mode"] == mode
            and int(data["step"]) > 0
            and stat.st_size > 0
            and data["config"]["horizon"] > 0
            and data["weights_sha256"] == _signature(path, stat.st_mtime_ns, stat.st_size, stat.st_ino)
        ):
            return data
    except (OSError, KeyError, ValueError, TypeError):
        pass
    return None


def available():
    if not (
        (ROOT / "XPolicyLab/policy/SGR_WAM/model.py").is_file()
        and (SGR_ROOT / "sgr/general/policy.py").is_file()
        and (RUNTIME / "vla/bin/python").is_file()
    ):
        return []
    valid = {mode for mode in ("bc", "joint") if manifest(mode)}
    return [key for key, (mode, _) in MODES.items() if mode in valid]


def with_policies(benchmarks):
    # Detect a newly exported checkpoint on refresh without restarting a shared server.
    keys = available()
    dojo = benchmarks["RoboDojo"]
    tasks = {task: keys + [key for key in values if key not in MODES] for task, values in dojo["tasks"].items()}
    return dict(benchmarks, RoboDojo=dict(dojo, tasks=tasks))


def configure(model, folder, cfg):
    mode, decision = MODES[cfg["policy"]]
    info = manifest(mode)
    if not info:
        raise FileNotFoundError(f"Expected a complete {mode} checkpoint in {directory(mode)}")
    root = directory(mode)
    model.update(checkpoint_path=str(root), decision=decision, intervention="none", revision=info["weights_sha256"])
    split = "held_out" if cfg["task"] in info["holdout"] else "seen" if cfg["task"] in info["tasks"] else "new"
    save(
        folder / "weights.json",
        dict(
            name="SGR_WAM",
            revision=info["weights_sha256"],
            source="project",
            path=str(root),
            files=2,
            downloadBytes=0,
            bytes=sum((root / f).stat().st_size for f in ("policy.safetensors", "policy.json")),
            step=info["step"],
            decision=decision,
            mode=mode,
            objective=info["objective"],
            parameters=info["parameters"],
            taskSplit=split,
        ),
    )
