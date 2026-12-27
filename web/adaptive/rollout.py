"""Evaluate one batch with the native simulator and a local ONNX model."""

from contextlib import ExitStack
import copy
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]


def capture(env, checkpoint, directory, *, delay=False):
    """Called after reset and initial reward check. Never pass diagnostics to the policy."""
    import cv2
    import numpy as np

    from utils.save_file import VideoStreamWriter

    sys.path.append(str(ROOT / ".runtime/netdeps"))
    from web.dojonet.runtime import Model

    ids = list(env.env_seeds)
    if len(ids) != 4 or None in ids or len(set(ids)) != 4:
        raise ValueError(ids)
    model = Model(checkpoint)
    agents = [copy.copy(model) for _ in ids]
    for agent in agents:
        agent.reset()
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.json").write_text(json.dumps(model.config, indent=2))
    traces = [[] for _ in ids]
    with ExitStack() as stack:
        videos = []
        for layout in ids:
            writer = VideoStreamWriter(str(out / f"{layout}.mp4"), 480, 960, 3, fps=25)
            stack.callback(writer.close, announce=False)
            videos.append(writer)
        while not env.is_episode_end():
            active = env.get_running_env_idx_list()
            if not active:
                raise RuntimeError("No active environments before termination")
            env.obs_manager.render_for_capture()
            data = env.obs_manager.get_obs(env_idx_list=active)
            pos, ori = env.reward_manager.func_parser.get_label_pose("coin0")
            bp, bo = env.reward_manager.func_parser.get_label_pose("piggy_bank")
            actions = []
            for i in active:
                obs = data[i]
                agent = agents[i]
                agent.update_obs(obs)
                action = agent.get_action()[0]
                if delay and 74 <= env.take_action_cnt[i] < 96:
                    for side in ("left", "right"):
                        action[side + "_ee_joint_state"][:] = 0.45
                actions.append(action)
                h, left, right = [
                    obs["vision"][k]["color"][:, :, :3] for k in ("cam_head", "cam_left_wrist", "cam_right_wrist")
                ]
                videos[i].append(np.hstack([h, np.vstack([cv2.resize(im, (320, 240)) for im in (left, right)])]))
                q = np.concatenate([obs["state"][s + "_arm_joint_state"] for s in ("left", "right")])
                u = np.concatenate(list(action.values()))
                traces[i].append(np.r_[q, u, agent.memory[0], pos[i], ori[i], bp[i], bo[i]])
            env.take_action_batch(actions, active)
    scores = env.reward_manager.get_score(reward_lst=[float(s) for s in env.success])
    for i, layout in enumerate(ids):
        info = dict(
            seed=env.seed_manager.eval_seed,
            layout_id=layout,
            steps=int(env.take_action_cnt[i]),
            success=bool(env.success[i]),
            score=float(scores[i]),
            unstable=bool(i in env.unstable_envs),
            sha256=model.config["sha256"]["model.onnx"],
            delay=delay,
        )
        assert len(traces[i]) == info["steps"]
        (out / f"{layout}.json").write_text(json.dumps(info, indent=2))
        np.save(out / f"{layout}.npy", np.asarray(traces[i]))
        print(out, info, flush=True)


class LocalClient:
    """The batch callback owns inference. No socket or external policy process."""

    def __init__(self, **kwargs):
        pass

    def call(self, func_name):
        if func_name != "reset":
            raise ValueError(func_name)


def main():
    # Import after setting the Isaac Lab launch arguments in rollout.sh.
    from src.eval_client import eval_env, main as client

    original = client.create_eval_env
    first = int(os.environ["ADAPT_FIRST"])
    name = os.environ["ADAPT_MODEL"]
    if name not in ("Adaptive", "DojoNetG", "AdaptiveNoDelta"):
        raise ValueError(name)
    folder = ROOT / "eval_result/Adaptive/reruns" / os.environ["ROBODOJO_RUN_ID"]

    def create(*args, **kwargs):
        env = original(*args, **kwargs)
        ids = list(range(first, first + 4))
        if not set(ids).issubset(env.seed_manager.seed_list):
            raise ValueError(ids)
        env.seed_manager.seed_list = ids
        env.seed_manager.st_idx = 0
        env.seed_manager.ed_idx = len(ids)
        env.eval_one_episode_batch = lambda: capture(
            env, ROOT / "checkpoints" / name, folder, delay=os.getenv("ADAPT_DELAY") == "1"
        )
        return env

    # Scope these bindings to this diagnostic worker, leaving the Web client intact.
    eval_env.WsModelClient = LocalClient
    client.create_eval_env = create
    client._eval_batch_from_deploy = lambda _: True
    client.main()


if __name__ == "__main__":
    main()
