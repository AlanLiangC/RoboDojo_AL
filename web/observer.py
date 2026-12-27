"""Web-only observer for one native RoboDojo simulation slot."""

import os
from pathlib import Path

from web.common import CameraFeed


def observe(env, vision):
    layout = env.env_seeds[0]
    if getattr(env, "_preview_layout", None) != layout:
        if getattr(env, "_preview", None) and env._preview.writer:
            env._preview.writer.abort()
        env._preview = CameraFeed(
            Path(os.environ["EVAL_WEB_DIR"]), len(env.eval_result["details"]) + 1, env.obs_manager.collect_freq
        )
        env._preview_layout = layout
    cameras = ("cam_head", "cam_left_wrist", "cam_right_wrist")
    env._preview.show([vision[key]["color"] for key in cameras], env.take_action_cnt[0], int(env.step_lim))


def commit(env, records):
    if records:
        env._preview.finish(**records[0], steps=int(env.take_action_cnt[0]), seed=env.eval_seed)
        env._preview = None
        env._preview_layout = None
