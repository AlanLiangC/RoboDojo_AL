"""Offline object intervention diagnostics. Never imported by the policy."""

import argparse
import json
from pathlib import Path

import numpy as np
from safetensors.torch import load_file
import torch
import torch.nn.functional as F

from .build import DEST
from .model import Reservoir

OBJECTS = ("coin0", "vertical_coin_stand", "piggy_bank")


def representations(model, file):
    with np.load(file) as data:
        images = [torch.from_numpy(data[k])[None] for k in ("rgb", "lw", "rw")]
    pixels = F.avg_pool2d(torch.cat(images).permute(0, 3, 1, 2).float(), 4, 4)
    x, y = model.components(model.tokens(*images))
    code = model.encode(*images)
    memory = torch.zeros(1, model.memory)
    joints = torch.zeros(1, 12)
    for _ in range(12):
        action, memory = model.advance(code, joints, memory)
    return {
        k: v.flatten().numpy()
        for k, v in dict(
            pixels=pixels,
            spatial=x[:, :192],
            pool=y,
            encoding=code,
            memory=memory,
            arm=action.reshape(2, 7)[:, :6],
            jaw=action.reshape(2, 7)[:, 6],
        ).items()
    }


def match(changes, reference=None):
    """Every query uses a different layout as its three-way reference.
    Report a fractional vote for ties. Ordered pairs are not independent samples.
    """
    n, c, d = changes.shape

    def normalize(x):
        return (x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)).reshape(n * c, d)

    query = normalize(changes)
    exemplars = query if reference is None else normalize(reference)
    sims = (query @ exemplars.T).reshape(n, c, n, c)
    votes = sims >= sims.max(-1, keepdims=True) - 1.0e-7
    weights = votes / votes.sum(-1, keepdims=True)
    different = ~np.eye(n, dtype=bool)
    confusion = weights.transpose(0, 2, 1, 3)[different].mean(0)
    return dict(accuracy=float(np.trace(confusion) / c), confusion=confusion.tolist())


def differences(samples, reverse=False):
    order = OBJECTS[::-1] if reverse else OBJECTS
    result = {}
    for k in samples[0]["full"]:
        changes = []
        noise = []
        for obs in samples:
            full = obs["full"][k]
            repeat = obs["repeat"][k]
            noise.append(np.linalg.norm((full + obs["restore_" + order[0]][k]) * 0.5 - repeat))
            baseline = repeat
            directions = []
            for obj in order:
                after = obs["restore_" + obj][k]
                directions.append((baseline + after) * 0.5 - obs[obj][k])
                baseline = after
            changes.append(directions[::-1] if reverse else directions)
        changes = np.stack(changes)
        result[k] = changes, noise
    return result


def analyze(data, reference=None):
    result = {}
    for k, (changes, noise) in data.items():
        if reference is not None:
            ref = reference[k][0]
            forward = match(changes, ref)
            backward = match(ref, changes)
            result[k] = dict(
                accuracy=(forward["accuracy"] + backward["accuracy"]) / 2,
                forward=forward,
                backward=backward,
                coin_vs_stand=(
                    match(changes[:, :2], ref[:, :2])["accuracy"] + match(ref[:, :2], changes[:, :2])["accuracy"]
                )
                / 2,
            )
            continue
        lengths = np.linalg.norm(changes, axis=2)
        result[k] = dict(
            **match(changes),
            coin_vs_stand=match(changes[:, :2])["accuracy"],
            median_norm=np.median(lengths, axis=0).tolist(),
            repeat_norm=float(np.median(noise)),
            norms=lengths.tolist(),
            repeat=np.asarray(noise).tolist(),
        )
    return result


def observe(model, folder, ids, reverse):
    tags = ["full", "repeat", *OBJECTS, *("restore_" + s for s in OBJECTS)]
    samples = [{tag: representations(model, folder / f"counter_{i}_{tag}.npz") for tag in tags} for i in ids]
    # Clamp current inputs and intervene only on memory at the next step.
    for sample in samples:
        code = torch.from_numpy(sample["full"]["encoding"])[None]
        for obs in sample.values():
            a, _ = model.advance(code, torch.zeros(1, 12), torch.from_numpy(obs["memory"])[None])
            obs["swap_arm"] = a.reshape(2, 7)[:, :6].flatten().numpy()
            obs["swap_jaw"] = a.reshape(2, 7)[:, 6].numpy()
    return differences(samples, reverse)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--cross", type=Path, help="Other capture order for bidirectional comparison")
    args = parser.parse_args()
    torch.set_num_threads(1)
    model = Reservoir().eval()
    model.load_state_dict(load_file(DEST / "model.safetensors"))
    ids = list(range(12, 20))
    samples = observe(model, args.folder, ids, args.reverse)
    reference = observe(model, args.cross, ids, not args.reverse) if args.cross else None
    metrics = analyze(samples, reference)
    report = dict(objects=OBJECTS, layouts=ids, reverse=args.reverse, metrics=metrics)
    if args.cross:
        report["cross"] = args.cross.name
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
