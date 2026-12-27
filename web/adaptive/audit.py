"""Same-input wrist ablation. The saved inputs are used for verification only."""

import json
import sys

import numpy as np
import torch

from .build import DEST, construct, without_delta

ROOT = DEST.parents[1]
DATA = ROOT / "eval_result/Adaptive"


@torch.no_grad()
def audit():
    sys.path.append(str(ROOT / ".runtime/netdeps"))
    from web.dojonet.runtime import Model

    torch.set_num_threads(1)
    models = [construct(), without_delta()]
    sessions = [Model(folder).session for folder in (DEST, DEST.parent / "AdaptiveNoDelta")]
    records = []
    for path in sorted((DATA / "inputs").glob("devC*.npz")):
        with np.load(path, allow_pickle=False) as frame:
            inputs = {k: frame[k] for k in ("rgb", "lw", "rw", "joints", "memory")}
        state = inputs["memory"]
        assert state.shape == (1, 29) and state[0, 0] == 213 + 16 * state[0, 27]
        outputs = []
        error = 0.0
        for model, session in zip(models, sessions, strict=True):
            out = session.run(None, inputs)
            expected = model(*(torch.from_numpy(x) for x in inputs.values()))
            for y, x in zip(out, expected, strict=True):
                error = max(error, float(np.abs(y - x.numpy()).max()))
            outputs.append(out)
        diff = outputs[0][1] - outputs[1][1]
        change = diff[0, 23:26].copy()
        diff[:, 23:26] = 0
        assert not diff.any() and error < 1e-4
        records.append(
            dict(
                frame=path.name,
                delta_mm=(change[:2] * 1000).tolist(),
                yaw_rad=float(change[2]),
                max_joint_change=float(abs(outputs[0][0] - outputs[1][0]).max()),
                max_runtime_error=error,
            )
        )
    assert len(records) == 8
    print(
        "Wrist changes",
        sum(bool(r["max_joint_change"]) for r in records),
        "runtime error",
        max(r["max_runtime_error"] for r in records),
    )
    (DATA / "audit.json").write_text(json.dumps(records, indent=2, allow_nan=False))


if __name__ == "__main__":
    audit()
