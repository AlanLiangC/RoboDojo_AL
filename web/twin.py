"""Run RoboTwin in its own SAPIEN environment. Native success checks only."""

import importlib
import os
from pathlib import Path
import random
import subprocess
import sys

import cv2
import numpy as np
import yaml

from web.common import ROOT, TWIN, CameraFeed, command, progress


def options(task, suite):
    def load(name):
        return yaml.safe_load(Path(name).read_text())

    args = load(f"task_config/{suite}.yml")
    robot = load("task_config/_embodiment_config.yml")[args["embodiment"][0]]["file_path"]
    args.update(
        task_name=task,
        task_config=suite,
        eval_mode=True,
        eval_video_log=False,
        dual_arm_embodied=True,
        left_robot_file=robot,
        right_robot_file=robot,
        left_embodiment_config=load(robot + "/config.yml"),
        right_embodiment_config=load(robot + "/config.yml"),
        save_freq=10,
        render_freq=0,
    )
    return args


def images(obs):
    return [obs["observation"][key]["rgb"] for key in ("head_camera", "left_camera", "right_camera")]


class NearestDemo:
    """Select a trajectory by head view, then track it with a local joint-state search."""

    def __init__(self, task, rgb):
        import pyarrow.parquet as pq

        root = ROOT / "data/RoboTwin"
        names = sorted(p.stem for p in (TWIN / "description/task_instruction").glob("*.json"))
        if len(names) != 50:
            raise ValueError("Expected 50 task blocks in FastWAM RoboTwin 2.0")
        base = names.index(task) * 550
        target = cv2.resize(rgb, (80, 60), interpolation=cv2.INTER_AREA).astype(float)
        distances = {}
        for i in range(base, base + 12):
            video = root / f"videos/chunk-{i // 1000:03}/observation.images.cam_high/episode_{i:06}.mp4"
            frame = subprocess.check_output(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-threads",
                    "2",
                    "-i",
                    str(video),
                    "-frames:v",
                    "1",
                    "-vf",
                    "scale=80:60:flags=area",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-",
                ]
            )
            delta = np.frombuffer(frame, np.uint8).reshape(target.shape) - target
            distances[i] = np.square(delta[15:50, 10:70]).mean()
        self.demo = min(distances, key=distances.get)
        table = pq.read_table(
            root / f"data/chunk-{self.demo // 1000:03}/episode_{self.demo:06}.parquet",
            columns=["observation.state", "action"],
        )
        self.states, self.actions = (np.array(col.to_pylist()) for col in table.columns)
        self.cursor = 0
        print(f"Selected demonstration {self.demo} ({len(self.actions)} actions)")

    def predict(self, q):
        start = self.cursor
        delta = self.states[start : start + 4] - q
        nearest = start + np.square(delta).sum(axis=1).argmin()
        self.cursor = min(nearest + 1, len(self.actions) - 1)
        return self.actions[nearest]


def run_episode(env, cfg, folder, episode):
    task = cfg["task"]
    seed = cfg["seed"] + episode - 1
    random.seed(seed)
    progress(folder, "初始化场景", episode=episode)
    env.setup_demo(now_ep_num=episode - 1, seed=seed, is_test=True, **options(task, cfg["suite"]))
    expert = cfg["policy"] == "expert"
    feed = CameraFeed(folder, episode, 25)
    obs = env.get_obs()
    feed.show(images(obs), 0, None if expert else env.step_lim)
    if expert:
        # RoboTwin calls _take_picture at save_freq physics ticks during play_once.
        def capture():
            feed.show(images(env.get_obs()), feed.writer.n_frames, None, "采样帧")

        env._take_picture = capture
        env.play_once()
        capture()
        success = bool(env.plan_success and env.check_success())
        extra = dict(plan_success=bool(env.plan_success), frames=feed.writer.n_frames)
    else:
        # The vendor initializes these success-check fields inside play_once only.
        module = sys.modules[type(env).__module__]
        if task == "open_laptop":
            face = module.get_face_prod(env.laptop.get_pose().q, [1, 0, 0], [1, 0, 0])
            env.arm_tag = module.ArmTag("left" if face > 0 else "right")
        if task in ("place_object_scale", "put_object_cabinet"):
            pos = env.object.get_pose().p
            env.arm_tag = module.ArmTag("right" if pos[0] > 0 else "left")
            env.origin_z = pos[2]
        policy = NearestDemo(task, images(obs)[0])
        while env.take_action_cnt < env.step_lim and not env.eval_success:
            q = env.robot.get_left_arm_jointState() + env.robot.get_right_arm_jointState()
            env.take_action(policy.predict(q), action_type="qpos")
            if env.take_action_cnt % 2 == 0 or env.eval_success:
                feed.show(images(env.get_obs()), env.take_action_cnt, env.step_lim)
        success = bool(env.eval_success)
        extra = dict(demo=policy.demo, steps=env.take_action_cnt)
    feed.finish(seed=seed, success=success, score=float(success), **extra)
    print(f"Episode {episode} | seed {seed} | success {success} | {extra}")


def main():
    folder, cfg = command()
    os.chdir(TWIN)
    sys.path.insert(0, str(TWIN))
    task = cfg["task"]
    cls = getattr(importlib.import_module(f"envs.{task}"), task)
    env = cls()
    for episode in range(1, cfg["episodes"] + 1):
        try:
            run_episode(env, cfg, folder, episode)
        finally:
            if hasattr(env, "scene"):
                env.close_env()


if __name__ == "__main__":
    main()
