"""Offline acceptance checks. Run in .runtime/dojo after setup_dojonet.sh."""

import json
from pathlib import Path
import sys
import unittest

import numpy as np
import onnx
from safetensors.torch import load_file
import torch

from web.dojonet.build_general import DEST, general
from web.dojonet.construct_weights import OUT, construct
from web.dojonet.fields import responses
from web.dojonet.general import General
from web.dojonet.model import DojoNet
from web.dojonet.reach_audit import fingertip

sys.path.append(str(Path(__file__).resolve().parents[1] / ".runtime/netdeps"))
from web.dojonet.runtime import Model  # noqa: E402


def sample(memory, x=180, right=True):
    # Deliberately synthetic inputs. The tests do not depend on a recorded episode.
    img = np.full((1, 480, 640, 3), [145, 80, 52], np.uint8)
    img[:, 240:244, x : x + 12] = [232, 183, 35]
    j = 487 if right else 126
    img[:, 210:266, j - 20 : j + 40] = [247, 176, 167]
    img[:, 235:238, j : j + 18] = 0
    return dict(
        rgb=img,
        lw=np.zeros_like(img),
        rw=np.zeros_like(img),
        joints=np.zeros((1, 12), np.float32),
        memory=np.zeros((1, memory), np.float32),
    )


class DojoNetTest(unittest.TestCase):
    folder = OUT
    network = DojoNet
    build = staticmethod(construct)

    def sample(self, *args, **kwargs):
        return sample(self.network.memory, *args, **kwargs)

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.s = Model(cls.folder).session
        cls.net = cls.network().eval()
        cls.net.load_state_dict(load_file(cls.folder / "model.safetensors"))

    def test_budget_and_independent_graph(self):
        graph = onnx.load(self.folder / "model.onnx")
        onnx.checker.check_model(graph)
        info = json.loads((self.folder / "config.json").read_text())
        self.assertEqual({n.name for n in graph.graph.input}, {"rgb", "lw", "rw", "joints", "memory"})
        self.assertFalse(graph.functions)
        for node in graph.graph.node:
            self.assertIn(node.domain, ["", "ai.onnx"])
            self.assertNotIn(node.op_type, ["Loop", "If", "Scan", "Sin", "Cos", "Atan", "Acos", "Asin"])
        n = sum(int(np.prod(x.dims)) for x in graph.graph.initializer)
        constants = sum(
            int(np.prod(a.t.dims)) for op in graph.graph.node if op.op_type == "Constant" for a in op.attribute
        )
        self.assertEqual((n, constants), (info["initializers"], info["constants"]))
        p = sum(t.numel() for t in self.net.state_dict().values())
        self.assertEqual(p, info["parameters"])
        self.assertLessEqual(max(p, n) + constants, 2_000_000)

    def test_zero_init_and_exact_reconstruction(self):
        self.assertFalse(any(torch.count_nonzero(p) for p in self.network().parameters()))
        for key, value in self.build().state_dict().items():
            self.assertTrue(torch.equal(self.net.state_dict()[key], value), key)
            self.assertTrue(torch.isfinite(value).all())

    def test_onnx_equivalence(self):
        for right in (False, True):
            data = self.sample(right=right)
            data["lw"][:, 198:246, 319:323] = [220, 170, 20]
            data["rw"][:, 198:246, 319:323] = [220, 170, 20]
            for k in (0, 42, 64, 65, 78, 104, 126, 173, 213, 227, 236, 291, 299):
                data["memory"][0, 0] = k
                out = self.s.run(None, data)
                py = self.net(*(torch.from_numpy(x) for x in data.values()))
                for a, b in zip(out, py, strict=True):
                    np.testing.assert_allclose(a, b.numpy(), atol=4e-5, rtol=1e-5)
                data["memory"] = out[1]

    def test_inputs_change_controls(self):
        controls = []
        for x, right in [(205, True), (235, True), (205, False)]:
            data = self.sample(x, right)
            _, data["memory"] = self.s.run(None, data)
            data["memory"][0, 0] = 63
            y, m = self.s.run(None, data)
            controls.append(y)
            self.assertEqual(m[0, 7], 1.0)
            np.testing.assert_equal(y[0, :6] if right else y[0, 7:13], 0.0)
        self.assertGreater(np.max(abs(controls[0] - controls[1])), 0.02)
        # An off-centre patch on the selected wrist must change the subsequent action.
        data = self.sample(290, False)
        _, data["memory"] = self.s.run(None, data)
        data["memory"][0, 0] = 64
        y0, _ = self.s.run(None, data)
        data["lw"][:, 201:243, 324:328] = [220, 170, 20]
        y1, _ = self.s.run(None, data)
        self.assertGreater(np.max(abs(y1 - y0)), 1e-5)

    def test_missing_image_and_reset(self):
        data = self.sample()
        data["rgb"].fill(0)
        data["joints"][:] = 0.1
        out, data["memory"] = self.s.run(None, data)
        data["memory"][0, 0] = 125
        out, _ = self.s.run(None, data)
        np.testing.assert_allclose(out.reshape(2, 7)[:, :6], 0.1)
        np.testing.assert_array_equal(out[0, [6, 13]], 1)
        model = Model(self.folder)
        model.memory.fill(7)
        model.reset()
        self.assertFalse(model.memory.any())

    def test_full_rollout(self):
        data = self.sample()
        out = []
        for _ in range(300):
            y, data["memory"] = self.s.run(None, data)
            out.append(y[0])
        commands = np.array(out)
        self.assertEqual(commands.shape, (300, 14))
        self.assertTrue(np.isfinite(commands).all())
        self.assertGreater(np.ptp(commands[:, 13]), 0.8)
        self.assertLess(np.max(abs(np.diff(commands, axis=0))), 0.2)
        np.testing.assert_allclose(commands[-1].reshape(2, 7)[:, :6], 0.0, atol=1e-5)
        np.testing.assert_allclose(commands[-1, [6, 13]], 1.0)


class GeneralTest(DojoNetTest):
    folder = DEST
    network = General
    build = staticmethod(general)

    def test_reobserve_after_occlusion(self):
        data = self.sample()
        clear = data["rgb"].copy()
        data["rgb"][:, 210:266, 467:527] = [145, 80, 52]
        _, data["memory"] = self.s.run(None, data)
        self.assertEqual(data["memory"][0, 26], 1)
        data["memory"][0, 0] = 13
        y, _ = self.s.run(None, data)
        np.testing.assert_allclose(y[0, [0, 7]], [1.2, -1.2])
        data["memory"][0, 0] = 18
        data["rgb"] = clear
        _, state = self.s.run(None, data)
        self.assertEqual(state[0, 7], 1)
        self.assertGreater(state[0, 4], 0.3)
        data["memory"] = state
        data["rgb"].fill(0)
        _, next_state = self.s.run(None, data)
        np.testing.assert_equal(next_state[0, 1:8], state[0, 1:8])

    def test_relay_in_both_directions(self):
        for x, right in [(109, True), (519, False)]:
            data = self.sample(x, right)
            _, data["memory"] = self.s.run(None, data)
            self.assertEqual(data["memory"][0, 27], 1)
            for time, expected in [(151, [0.1, 0.5]), (164, [0.1, 0.1]), (173, [0.55, 0.1]), (299, [1, 1])]:
                data["memory"][0, 0] = time
                y, state = self.s.run(None, data)
                np.testing.assert_allclose(y[0, [6, 13] if right else [13, 6]], expected, atol=1e-5)
                py = self.net(*(torch.from_numpy(v) for v in data.values()))
                for a, b in zip((y, state), py, strict=True):
                    np.testing.assert_allclose(a, b.numpy(), atol=4e-5, rtol=1e-5)

    def test_failed_second_view_returns_home(self):
        data = self.sample()
        data["joints"].fill(0.15)
        data["rgb"].fill(125)
        for t in (0, 14, 18, 41, 79, 165, 262, 299):
            data["memory"][0, 0] = t
            y, data["memory"] = self.s.run(None, data)
            self.assertEqual(data["memory"][0, 7], 0)
            if t >= 41:
                np.testing.assert_allclose(y.reshape(2, 7)[:, :6], 0.15, atol=1e-5)
                np.testing.assert_allclose(y[0, [6, 13]], 1)

    def test_reach_audit_forward_kinematics(self):
        for side in (-1, 1):
            for x, y, a, z, lean in [
                (0.32, -0.17, 0.1, 0.889, 0),
                (0.0043, -0.175, 0, 0.96, 1.3),
                (-0.10, -0.16, -0.25, 0.789, 1.025),
            ]:
                joints = responses(side, x, y, a, z, lean)
                measured = fingertip(joints[None], side)
                np.testing.assert_allclose(measured[0], [side * x, y, z], atol=1e-8)
