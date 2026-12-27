"""Run with the project RoboDojo interpreter."""

import json
import sys
import unittest

import numpy as np
import onnx
from safetensors.torch import load_file
import torch

from web.blackbox.analysis import OBJECTS, analyze, differences, match
from web.blackbox.build import DEST, construct
from web.blackbox.model import Reservoir

sys.path.append(str(DEST.parents[1] / ".runtime/netdeps"))
from web.dojonet.runtime import Model  # noqa: E402


class BlackBoxTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.model = Model(DEST)
        cls.net = Reservoir().eval()
        cls.net.load_state_dict(load_file(DEST / "model.safetensors"))

    def test_graph(self):
        graph = onnx.load(DEST / "model.onnx")
        onnx.checker.check_model(graph)
        self.assertEqual([n.name for n in graph.graph.input], ["rgb", "lw", "rw", "joints", "memory"])
        info = json.loads((DEST / "config.json").read_text())
        self.assertEqual(info["memory"], 512)
        count = sum(t.numel() for t in self.net.parameters())
        self.assertEqual(count, info["parameters"])
        params = sum(int(np.prod(v.dims)) for v in graph.graph.initializer)
        const = sum(int(np.prod(a.t.dims)) for n in graph.graph.node if n.op_type == "Constant" for a in n.attribute)
        self.assertEqual([params, const], [info["initializers"], info["constants"]])
        self.assertLessEqual(max(count, params) + const, 2000000)
        for n in graph.graph.node:
            self.assertIn(n.domain, ["", "ai.onnx"])
            self.assertNotIn(n.op_type, ["Loop", "Scan", "If", "Acos", "Asin", "Cos", "Sin", "Atan"])

    def test_reconstruction(self):
        expected = construct().state_dict()
        self.assertFalse(any(p.requires_grad for p in self.net.parameters()))
        for k, v in self.net.state_dict().items():
            torch.testing.assert_close(v, expected[k], atol=2e-6, rtol=2e-6)

    def test_camera_and_memory_influence(self):
        values = [torch.zeros((1, 480, 640, 3), dtype=torch.uint8) for _ in range(3)]
        values.extend([torch.zeros(1, 12), torch.zeros(1, 512)])
        base = self.net(*values)[0]
        for i in range(5):
            x = list(values)
            x[i] = x[i].clone()
            if i < 3:
                x[i][:, 137:265, 209:404] = 211
            else:
                x[i][:, :7] = 0.4
            self.assertGreater((base - self.net(*x)[0]).abs().max().item(), 1e-6)

    def test_onnx_against_torch(self):
        rng = np.random.default_rng(31)
        frames = [rng.integers(0, 256, (1, 480, 640, 3), dtype=np.uint8) for _ in range(3)]
        q = np.zeros((1, 12), np.float32)
        mem = np.zeros((1, 512), np.float32)
        for _ in range(12):
            values = frames + [q, mem]
            inputs = dict(zip(["rgb", "lw", "rw", "joints", "memory"], values, strict=True))
            a, mem = self.model.session.run(None, inputs)
            p, s = self.net(*(torch.from_numpy(t) for t in values))
            np.testing.assert_allclose(a, p.numpy(), atol=3e-5)
            np.testing.assert_allclose(mem, s.numpy(), atol=3e-5)
            hands = a.reshape(2, 7)
            self.assertTrue(np.all((hands[:, 6] >= 0) & (hands[:, 6] <= 1)))
            new = hands[:, :6].reshape(1, 12)
            self.assertLessEqual(np.max(abs(q - new)), 0.045001)
            q = new

    def test_gram_permutation(self):
        f = torch.randn(3, 30, 40, 32)
        shuffled = f.reshape(3, -1, 32)[:, torch.randperm(1200)].reshape_as(f)
        x, y = self.net.components(f)
        a, b = self.net.components(shuffled)
        torch.testing.assert_close(y, b, atol=1.0e-5, rtol=1.0e-5)
        self.assertFalse(torch.allclose(x, a))

    def test_diagnostic_ties(self):
        self.assertAlmostEqual(match(np.zeros((8, 3, 4)))["accuracy"], 1 / 3)
        self.assertAlmostEqual(match(np.tile(np.eye(3), (8, 1, 1)))["accuracy"], 1)

    def test_cross_order_alignment(self):
        groups = []
        for reverse in [False, True]:
            frame = {"full": {"x": np.zeros(3)}, "repeat": {"x": np.zeros(3)}}
            value = np.zeros(3)
            for name in OBJECTS[::-1] if reverse else OBJECTS:
                after = value + 0.2
                frame[name] = {"x": (value + after) / 2 - np.eye(3)[OBJECTS.index(name)]}
                frame["restore_" + name] = {"x": after}
                value = after
            groups.append(differences([frame] * 8, reverse))
        self.assertAlmostEqual(analyze(*groups)["x"]["accuracy"], 1)
        vectors = groups[0]["x"][0]
        self.assertAlmostEqual(match(vectors, np.roll(vectors, 1, axis=1))["accuracy"], 0)
