"""Direct construction. No data loader, optimisation or fitting."""

import hashlib
import json
from pathlib import Path

import numpy as np
from safetensors.torch import load_file, save_file
import torch

from .fields import GRIDS, coefficients, transit
from .model import DojoNet

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "checkpoints/DojoNet"


def put(p, v):
    p.copy_(torch.as_tensor(v, dtype=p.dtype).expand_as(p))


def positional(pool, x0, y0, z, scale, bias):
    h, w = pool.x.shape[2:]
    f = 6400 / 22.212
    v = (239.5 - y0 - np.arange(h)[:, None]) / f
    d = (1.308 - z) / (np.sqrt(0.75) - 0.5 * v)
    put(pool.x, (np.arange(w)[None, :] + x0 - 319.5) * d / f)
    put(pool.y, (0.5 + np.sqrt(0.75) * v) * d - 0.41)
    knots = np.linspace(-4, 4, 129)
    slopes = np.diff(0.5 * np.arctan(knots)) * 16
    put(pool.in_rot.weight, 1)
    put(pool.in_rot.bias, -knots)
    put(pool.out_rot.weight, np.diff(np.r_[0, slopes, 0]))
    put(pool.out_rot.bias, 0.5 * np.arctan(-4))
    put(pool.project.weight, np.diag([1, 1, scale]))
    put(pool.project.bias, [0, bias, 0])


def wrist_embedding(pool, first_row, height, lean):
    # Positional embeddings relative to a nominal fingertip frame.
    h, w = pool.x.shape[2:]
    positional(pool, 0, 0, 0.785, 1, 0)
    f = 640 * 13 / 20.955
    u, v = np.meshgrid((np.arange(w) + (271 if w == 99 else 285) - 319.5) / f, (239.5 - first_row - np.arange(h)) / f)
    si, co = np.sin(lean), np.cos(lean)
    forward = np.array([-si, 0, -co])
    up = np.array([-co, 0, si])
    origin = -0.07277 * forward + 0.0509 * up
    ray = (
        np.sqrt(0.75) * forward
        - 0.5 * up
        + u[..., None] * np.array([0, 1, 0])
        + v[..., None] * (0.5 * forward + np.sqrt(0.75) * up)
    )
    pts = origin + ray * ((height - origin[2]) / ray[:, :, 2:3])
    put(pool.x, pts[:, :, 0])
    put(pool.y, pts[:, :, 1])


@torch.no_grad()
def construct():
    net = DojoNet().eval()
    h = net.head
    # Opponent colour halfspaces, followed by clipped activation and min pooling.
    p = 15.5 / 30
    q = 25.5 / 30
    put(
        h.colour[:, :, 0, 0],
        [
            [-p, 1, p - 1],
            [1, -q, q - 1],
            [1 - 100.5 / 255, 0, -1],
            [1, 0, 0],
            [0, 1, 0],
            [-1, 0, 0],
            [0, -1, 0],
            [0, 0, -1],
        ],
    )
    put(h.bias, [0.5, 0.5, 0.5, -80, -25, 80, 80, 80])
    put(h.detector, [5, 158, 3, 12])
    put(h.slot_prior, (np.abs(np.arange(512) - 255.5) > 145) * 1.0)
    h.surround[0, 0, 0:2, :] = 1 / 6
    h.surround[1, 0, -2:, :] = 1 / 6
    positional(h.coin, 75, 185, 0.785, 0.72, -0.003)
    positional(h.slot, 64, 225, 0.8755, 1.0, 0.0008)
    w = net.wrist
    put(w.colour, h.colour)
    put(w.bias, h.bias)
    p = 14.5 / 30
    put(w.colour[0, :, 0, 0], [-p, 1, p - 1])
    put(w.colour[2, :, 0, 0], [1 - 120.5 / 255, 0, -1])
    put(w.bias[3], -85)
    put(w.bias[5:], 105)
    put(w.offset, [0.00045, 0.00165])
    put(w.key.weight, 1)
    put(w.key.bias, [-64, -213])
    put(net.blend.weight, 0.125)
    put(net.blend.bias, -8)
    wrist_embedding(w.steep, 150, 0.7854 - 0.811, 1.025)
    wrist_embedding(w.vertical, 150, 0.7854 - 0.811, 0)
    wrist_embedding(w.slit, 86, 0.875 - 0.965, 0)
    for name, axes in GRIDS.items():
        field = getattr(net, name)
        for block, (start, step, n) in zip([field.u, field.v, field.angle], axes):
            put(block.affine.weight, 1 / step)
            put(block.affine.bias, -start / step - np.arange(n))
        put(field.readout.weight, coefficients(name))
    put(net.transit.weight, transit())
    put(net.route.weight, 5)
    put(net.route.bias, 0.5)
    put(net.span.weight, 600)
    put(net.span.bias, 0.5 - 600 * 0.462**2)
    put(net.compensation, [-0.0072, 0, 0])
    put(net.rate, 1)
    # Smooth temporal basis coordinates. Projection columns are differences
    # between basis vectors, never absolute per-frame actions.
    widths = np.array([42, 14, 10, 10, 10, 20, 43, 37, 20, 6, 13, 38])
    gaps = np.array([4, 4, 4, 6, 0, 3, 3, 3, 3, 7, 0, 0])
    offsets = np.cumsum(widths + gaps) - widths - gaps
    assert (widths + gaps).sum() == 300
    put(net.pulse.weight, (1 / widths)[:, None])
    put(net.pulse.bias, -offsets / widths)
    basis = np.eye(9)[[0, 1, 2, 3, 3, 4, 5, 6, 7, 8, 8, 7, 0]]
    grip = [1, 0.45, 0.45, 0.45, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.50, 1, 1]
    proj = np.column_stack((basis, grip))
    put(net.mix.weight, np.diff(proj, axis=0).T)
    put(net.mix.bias, proj[0])
    return net


def export(out=OUT, factory=construct):
    import onnx

    out.mkdir(parents=True, exist_ok=True)
    net = factory()
    weights = out / "model.safetensors"
    graph = out / "model.onnx"
    save_file(net.state_dict(), weights)
    model = type(net)().eval()
    model.load_state_dict(load_file(weights))
    args = (torch.zeros((1, 480, 640, 3), dtype=torch.uint8),) * 3 + (torch.zeros(1, 12), torch.zeros(1, model.memory))
    torch.onnx.export(
        model,
        args,
        graph,
        input_names=["rgb", "lw", "rw", "joints", "memory"],
        output_names=["action", "next_memory"],
        opset_version=17,
        dynamo=False,
    )
    proto = onnx.load(graph)
    onnx.checker.check_model(proto)
    number = sum(t.numel() for t in model.state_dict().values())
    initial = sum(int(np.prod(x.dims)) for x in proto.graph.initializer)
    const = sum(int(np.prod(a.t.dims)) for n in proto.graph.node if n.op_type == "Constant" for a in n.attribute)
    assert max(number, initial) + const <= 2_000_000
    info = dict(
        parameters=number,
        initializers=initial,
        constants=const,
        memory=model.memory,
        opset=17,
        sha256={path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in [weights, graph]},
    )
    (out / "config.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info)


if __name__ == "__main__":
    export()
