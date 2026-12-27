"""Thin XPolicyLab adapter. The ONNX session owns all policy computation."""

import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort


class Model:
    def __init__(self, directory=None):
        folder = Path(directory) if directory else Path(__file__).resolve().parents[2] / "checkpoints/DojoNet"
        self.config = json.loads((folder / "config.json").read_text())
        graph = (folder / "model.onnx").read_bytes()
        if hashlib.sha256(graph).hexdigest() != self.config["sha256"]["model.onnx"]:
            raise ValueError("DojoNet model and manifest disagree")
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = 1
        self.session = ort.InferenceSession(graph, opt, providers=["CPUExecutionProvider"])
        self.reset()
        print("DojoNet ONNX Runtime", self.config, flush=True)

    def reset(self):
        self.memory = np.zeros((1, self.config["memory"]), np.float32)
        self.obs = None

    def update_obs(self, obs):
        self.obs = obs

    def get_action(self):
        obs = self.obs
        data = {
            key: np.ascontiguousarray(obs["vision"][cam]["color"][None, :, :, :3], dtype=np.uint8)
            for key, cam in [("rgb", "cam_head"), ("lw", "cam_left_wrist"), ("rw", "cam_right_wrist")]
        }
        keys = ["left", "right"]
        data["joints"] = np.concatenate([obs["state"][s + "_arm_joint_state"] for s in keys]).astype(np.float32)[None]
        data["memory"] = self.memory
        command, self.memory = self.session.run(None, data)
        if not np.isfinite(command).all():
            raise ValueError("Non-finite DojoNet action")
        result = {}
        for side, row in zip(keys, command.reshape(2, 7), strict=True):
            result[side + "_arm_joint_state"] = row[:6]
            result[side + "_ee_joint_state"] = row[6:]
        return [result]
