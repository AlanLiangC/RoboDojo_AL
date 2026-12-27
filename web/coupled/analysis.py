"""Offline paired measurements. Never imported by the policy or the simulator."""

from itertools import permutations, product
import json
from pathlib import Path

import numpy as np
from safetensors.torch import load_file
import torch

from web.blackbox.analysis import analyze
from web.blackbox.model import Reservoir
from web.dojonet.reach_audit import fingertip

from .build import DEST
from .capture import LAYOUTS, OBJECTS, order
from .model import Lateral

ROOT = Path("eval_result/Coupled")
MODELS = {"original": "BlackBox", "test": "Coupled", "static": "CoupledStatic"}


def activations(net, images):
    if isinstance(net, Reservoir):
        x, y = net.components(net.tokens(*images))
        x = x[:, :192]
    else:
        x, y = net.features(*images)
    code = net.encode(*images)
    joints = torch.zeros(1, 12)
    memory = torch.zeros(1, net.memory)
    for _ in range(12):
        action, memory = net.advance(code, joints, memory)
    state = memory if isinstance(net, Reservoir) else memory.reshape(2, -1)[:, :256]
    return {
        k: v.flatten().numpy()
        for k, v in dict(
            spatial=x, pool=y, code=code, state=state, arm=action.reshape(2, 7)[:, :6], jaw=action.reshape(2, 7)[:, 6]
        ).items()
    }


def changes(samples, reverse):
    result = {}
    for k in samples[0]["full"]:
        directions = []
        noise = []
        for j, obs in zip(LAYOUTS, samples, strict=True):
            prev = obs["repeat"][k]
            noise.append(np.linalg.norm(obs["full"][k] - prev))
            delta = {}
            for name in order(j, reverse):
                nxt = obs["restore_" + name][k]
                delta[name] = 0.5 * (prev + nxt) - obs[name][k]
                prev = nxt
            directions.append([delta[name] for name in OBJECTS])
        result[k] = np.stack(directions), noise
    return result


def binary_null(first, second):
    """Keep both orders paired, swapping the two labels independently per layout."""

    def votes(queries, refs):
        def unit(x):
            pair = x[:, :2]
            return pair / np.maximum(np.linalg.norm(pair, axis=-1, keepdims=True), 1e-12)

        cos = np.einsum("iad,jbd->ijab", unit(queries), unit(refs))
        ties = cos >= cos.max(axis=-1, keepdims=True) - 1e-7
        return (ties / ties.sum(axis=-1, keepdims=True)).trace(axis1=-2, axis2=-1) / 2

    hit = (votes(first, second) + votes(second, first)) / 2
    n = len(hit)
    mask = ~np.eye(n, dtype=bool)
    assignments = np.array(list(product((0, 1), repeat=n)))
    same = assignments[:, :, None] == assignments[:, None, :]
    scores = np.where(same, hit, 1 - hit)[:, mask].mean(1)
    drop = [
        hit[np.ix_(idx, idx)][~np.eye(n - 1, dtype=bool)].mean()
        for idx in (np.delete(np.arange(n), k) for k in range(n))
    ]
    return dict(accuracy=float(scores[0]), tail=float(np.mean(scores >= scores[0] - 1e-9)), drop_one=list(drop))


@torch.no_grad()
def interventions(folder):
    torch.set_num_threads(2)
    nets = {}
    for tag, name in MODELS.items():
        net = (Reservoir if tag == "original" else Lateral)().eval()
        net.load_state_dict(load_file(DEST.parent / name / "model.safetensors"))
        nets[tag] = net
    tags = ["full", "repeat", *OBJECTS, *("restore_" + n for n in OBJECTS)]
    data = {}
    for group in ("forward", "reverse", "sham"):
        reps = {name: [] for name in nets}
        for j in LAYOUTS:
            frames = {name: {} for name in nets}
            for phase in tags:
                with np.load(folder / group / f"counter_{j}_{phase}.npz") as f:
                    images = [torch.from_numpy(f[key])[None] for key in ("rgb", "lw", "rw")]
                for name, net in nets.items():
                    frames[name][phase] = activations(net, images)
            for name in nets:
                reps[name].append(frames[name])
            print(group, j, flush=True)
        data[group] = {name: changes(rep, group == "reverse") for name, rep in reps.items()}
    return {
        name: dict(
            cross=analyze(data["forward"][name], data["reverse"][name]),
            sham=analyze(data["sham"][name]),
            null={
                k: binary_null(data["forward"][name][k][0], data["reverse"][name][k][0]) for k in data["forward"][name]
            },
        )
        for name in nets
    }


def paired_distance(matrix):
    n = len(matrix)
    assert matrix.shape == (n, n)
    assignments = np.asarray(list(permutations(range(n))))
    means = matrix[np.arange(n), assignments].mean(1)
    return dict(
        actual=float(np.trace(matrix) / n),
        other=float(matrix[~np.eye(n, dtype=bool)].mean()),
        rank_fraction=float(np.mean(means <= means[0] + 1e-9)),
        matrix=matrix.tolist(),
    )


@torch.no_grad()
def one_step(trace, net):
    """Counterfactual at each recorded input, with no propagation between steps."""
    data = torch.as_tensor(trace, dtype=torch.float32)
    state = data[:, 26:].reshape(-1, 2, 518)
    old, avg, prev = torch.cat((torch.zeros_like(state[:1]), state[:-1])).split((256, 256, 6), dim=2)
    q = data[:, :12].reshape(-1, 2, 6) * net.mirror
    # Invert the slow trace update to recover the projected visual drive.
    delta = (state[:, :, 256:512] - avg) / 0.20
    u = avg + delta
    base = u - 0.68 * u.flip(1)
    visual = net.feedback[0] * delta
    motor = net.feedback[1] * net.body(q - prev) * delta

    def read(drive):
        h = old + net.leak * (torch.tanh(net.recur(old) + drive) - old)
        target = net.centre + net.gain * torch.tanh(net.read(h))
        arms = q + 0.045 * torch.tanh((target[:, :, :6] - q) * 1.8)
        return torch.cat((arms * net.mirror, torch.sigmoid(target[:, :, 6:])), 2)

    full = read(base + visual + motor)
    error = float((full.reshape(-1, 14) - data[:, 12:26]).abs().max())
    assert error < 1e-5, error
    gaps = []
    for reduced in (base + visual, base + motor, base):
        dif = (full - read(reduced)).abs()
        gaps.append(torch.stack([dif[:, :, :6].mean((1, 2)), dif[:, :, 6].mean(1)], 1))
    return error, torch.stack(gaps, 1).numpy()


def feedback_audit():
    net = Lateral().eval()
    net.load_state_dict(load_file(DEST / "model.safetensors"))
    values = [one_step(np.load(ROOT / "test" / f"{j}.npy"), net) for j in LAYOUTS]
    diffs = np.concatenate([gaps for _, gaps in values])
    result = dict(max_error=max(error for error, _ in values), steps=len(diffs))
    for i, name in enumerate(["without_motion", "without_visual", "without_both"]):
        result[name] = dict(
            arm_mean_rad=float(diffs[:, i, 0].mean()),
            jaw_mean=float(diffs[:, i, 1].mean()),
            jaw_p95=float(np.percentile(diffs[:, i, 1], 95)),
        )
    return result


def behavior(tag):
    paths = Path("Assets/Eval_Layout/RoboDojo/arx_x5/1")
    coins = np.asarray(
        [json.loads((paths / f"deposit_coin_{j}.json").read_text())["Rigid"]["coin"][0]["default_pos"] for j in LAYOUTS]
    )
    # Offline approximation from recorded observations to the initial target, not a contact test.
    gaps = []
    jaw = []
    for j in LAYOUTS:
        trace = np.load(ROOT / tag / f"{j}.npy")
        fingers = np.concatenate([fingertip(trace[:, :6], -1), fingertip(trace[:, 6:12], 1)])
        gaps.append(np.linalg.norm(fingers[:, None, :] - coins, axis=-1).min(0) * 1000)
        jaw.append(trace[:, 18] - trace[:, 25])
    n = min(map(len, jaw))
    correlation = np.corrcoef([row[:n] for row in jaw])
    return dict(
        correlation=float(correlation[np.triu_indices(len(jaw), 1)].mean()),
        left_smaller=int((np.concatenate(jaw) < 0).sum()),
        steps=sum(map(len, jaw)),
        mean_std=float(np.mean([d.std() for d in jaw])),
        distance=paired_distance(np.stack(gaps)),
    )


if __name__ == "__main__":
    metrics = interventions(ROOT)
    (ROOT / "diagnostics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False))
