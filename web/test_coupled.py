"""Run with the project's RoboDojo Python."""

import json
import sys
import unittest

import numpy as np
import onnx
from safetensors.torch import load_file
import torch

from web.coupled.analysis import binary_null, changes, one_step, paired_distance
from web.coupled.build import DEST, ablation, construct
from web.coupled.capture import LAYOUTS, OBJECTS, order

sys.path.append(str(DEST.parents[1] / ".runtime/netdeps"))
from web.dojonet.runtime import Model  # noqa: E402


class CoupledTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.net = construct()
        cls.model = Model(DEST)

    def test_bound(self):
        graph = onnx.load(DEST / "model.onnx")
        onnx.checker.check_model(graph)
        self.assertEqual([x.name for x in graph.graph.input], ["rgb", "lw", "rw", "joints", "memory"])
        count = sum(v.numel() for v in self.net.parameters())
        initial = sum(int(np.prod(t.dims)) for t in graph.graph.initializer)
        constants = sum(
            int(np.prod(a.t.dims)) for n in graph.graph.node if n.op_type == "Constant" for a in n.attribute
        )
        cfg = json.loads((DEST / "config.json").read_text())
        self.assertEqual([count, initial, constants], [cfg["parameters"], cfg["initializers"], cfg["constants"]])
        self.assertLessEqual(max(initial, count) + constants, 2000000)
        self.assertFalse(any(p.requires_grad for p in self.net.parameters()))

    def test_weights(self):
        weights = load_file(DEST / "model.safetensors")
        for key, value in self.net.state_dict().items():
            torch.testing.assert_close(value, weights[key], atol=2e-6, rtol=2e-6)
        other = ablation().state_dict()
        self.assertEqual([k for k, v in self.net.state_dict().items() if not v.equal(other[k])], ["feedback"])
        self.assertEqual(other["feedback"].count_nonzero(), 0)

    def test_rollout(self):
        rng = np.random.default_rng(820)
        memory = np.zeros((1, self.net.memory), np.float32)
        q = np.zeros((1, 12), np.float32)
        for _ in range(10):
            frames = [rng.integers(0, 256, (1, 480, 640, 3), dtype=np.uint8) for _ in range(3)]
            values = frames + [q, memory]
            action, memory = self.model.session.run(
                None, dict(zip(["rgb", "lw", "rw", "joints", "memory"], values, strict=True))
            )
            a, m = self.net(*(torch.from_numpy(x) for x in values))
            np.testing.assert_allclose(a.numpy(), action, atol=4e-5)
            np.testing.assert_allclose(m.numpy(), memory, atol=4e-5)
            hands = action.reshape(2, 7)
            self.assertTrue(np.all((hands[:, 6] >= 0) & (hands[:, 6] <= 1)))
            new = hands[:, :6].reshape(1, 12)
            self.assertLessEqual(abs(new - q).max(), 0.045001)
            q = new

    def test_feedback(self):
        generator = torch.Generator().manual_seed(99)
        frames = [torch.randint(0, 256, (1, 480, 640, 3), dtype=torch.uint8, generator=generator) for _ in range(3)]
        q = torch.ones(1, 12) * 0.2
        zero = torch.zeros((1, self.net.memory))
        base, mem = self.net(*frames, q, zero)
        for i in range(3):
            changed = frames.copy()
            changed[i] = torch.zeros_like(changed[i])
            other, _ = self.net(*changed, q, zero)
            self.assertGreater((base - other).abs().max().item(), 1e-6)
        code = self.net.encode(*frames)
        no_motion = mem.clone()
        no_motion.reshape(2, -1)[:, -6:] = 0
        for net, expect in [(self.net, True), (ablation(), False)]:
            aa = net.advance(code, q, mem)[0]
            bb = net.advance(code, q, no_motion)[0]
            self.assertEqual((aa - bb).abs().max().item() > 1e-6, expect)

    def test_order(self):
        for rev in [False, True]:
            samples = []
            for layout in LAYOUTS:
                frame = {"full": {"x": np.zeros(3)}, "repeat": {"x": np.zeros(3)}}
                for i, name in enumerate(order(layout, rev)):
                    frame[name] = {"x": np.full(3, i + 0.5) - np.eye(3)[OBJECTS.index(name)]}
                    frame["restore_" + name] = {"x": np.full(3, i + 1)}
                samples.append(frame)
            matrix = changes(samples, rev)["x"][0]
            np.testing.assert_array_equal(matrix, np.tile(np.eye(3), (len(LAYOUTS), 1, 1)))

    def test_permutation(self):
        self.assertEqual(paired_distance(np.ones((4, 4)))["rank_fraction"], 1)
        self.assertAlmostEqual(paired_distance(1 - np.eye(4))["rank_fraction"], 1 / 24)

    def test_label_swaps(self):
        both = np.tile(np.eye(3), (8, 1, 1))
        self.assertAlmostEqual(binary_null(both, both)["tail"], 2 / 256)
        self.assertAlmostEqual(binary_null(both, both * 0)["accuracy"], 0.5)
        self.assertAlmostEqual(binary_null(both, both * 0)["tail"], 1)

    def test_reconstruct_visual_drive(self):
        gen = torch.Generator().manual_seed(111)
        rows = []
        memory = torch.zeros(1, self.net.memory)
        for _ in range(12):
            q = torch.rand(1, 12, generator=gen)
            code = torch.randn(2, 256, generator=gen)
            a, memory = self.net.advance(code, q, memory)
            rows.append(torch.cat((q, a, memory), 1))
        error, gaps = one_step(torch.cat(rows), self.net)
        self.assertLess(error, 1e-5)
        self.assertGreater(gaps[:, 0, 1].max(), 0)
