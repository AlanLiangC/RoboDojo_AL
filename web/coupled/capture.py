"""Diagnostic-only render interventions for a paused four-scene Isaac Sim batch."""

from itertools import permutations
from pathlib import Path

import numpy as np

OBJECTS = ("coin0", "vertical_coin_stand", "piggy_bank")
LAYOUTS = tuple(range(20, 28))
ORDERS = tuple(permutations(OBJECTS))


def order(layout, reverse):
    seq = ORDERS[LAYOUTS.index(layout) % len(ORDERS)]
    return seq[::-1] if reverse else seq


def capture(env, first, folder):
    import carb
    import omni.usd
    from pxr import UsdGeom

    stage = omni.usd.get_context().get_stage()
    settings = carb.settings.get_settings()
    lm = env.scene_manager.layout_manager
    aa = "/rtx/post/aa/op"
    previous = settings.get_as_int(aa)
    ids = list(range(4))
    assert list(env.env_seeds) == list(range(first, first + 4))

    def snap(group, names):
        settings.set_int(aa, 0)
        try:
            for _ in range(2):
                env.obs_manager.render_for_capture()
        finally:
            settings.set_int(aa, previous)
        for _ in range(12):
            env.obs_manager.render_for_capture()
        frames = env.obs_manager.get_obs(env_idx_list=ids)
        for idx in ids:
            path = Path(folder) / group / f"counter_{first + idx}_{names[idx]}.npz"
            path.parent.mkdir(parents=True, exist_ok=True)
            cams = frames[idx]["vision"]
            head, left, right = [cams[c]["color"][:, :, :3] for c in ("cam_head", "cam_left_wrist", "cam_right_wrist")]
            np.savez(path, rgb=head, lw=left, rw=right)
        print("Captured", group, first, names, flush=True)

    for group in ("forward", "sham", "reverse"):
        snap(group, ["full"] * 4)
        snap(group, ["repeat"] * 4)
        for slot in range(3):
            names = [order(first + i, group == "reverse")[slot] for i in ids]
            restore = []
            try:
                if group != "sham":
                    for idx, name in enumerate(names):
                        obj = lm.get_scene_object(idx, lm.get_instance_name(idx, name))
                        prim = stage.GetPrimAtPath(str(obj.usd_prim_path))
                        assert prim.IsValid()
                        attr = UsdGeom.Imageable(prim).GetVisibilityAttr()
                        restore.append((attr, attr.Get()))
                        attr.Set(UsdGeom.Tokens.invisible)
                snap(group, names)
            finally:
                for attr, value in restore:
                    attr.Set(value)
            snap(group, ["restore_" + s for s in names])
