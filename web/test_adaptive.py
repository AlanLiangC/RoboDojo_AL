"""Acceptance and causal tests for the inherited policy."""

import numpy as np
from safetensors.torch import load_file
import torch

from web import test_dojonet
from web.adaptive.build import BASE, DEST, construct, without_delta
from web.adaptive.model import SmoothRecovery
from web.dojonet.general import General


class AdaptiveTest(test_dojonet.GeneralTest):
    folder = DEST
    network = SmoothRecovery
    build = staticmethod(construct)

    def test_base_is_preserved(self):
        inherited = load_file(BASE / "model.safetensors")
        changed = {k: int((v != self.net.state_dict()[k]).sum()) for k, v in inherited.items()}
        self.assertEqual({k: n for k, n in changed.items() if n}, {"relay.bias": 1})
        model = General().eval()
        model.load_state_dict(inherited)
        off = construct(0)
        data = test_dojonet.sample(28)
        for k in (0, 18, 64, 80, 104, 213, 230, 299):
            data["memory"][0, 0] = k
            args = [torch.from_numpy(t) for t in data.values()]
            expected = model(*args)
            actual = off(*args)
            for a, b in zip(actual, expected, strict=True):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
            data["memory"] = expected[1].numpy()

    def test_ablation_changes_only_wrist_output(self):
        state = without_delta().state_dict()
        self.assertEqual({k for k, v in self.net.state_dict().items() if not torch.equal(v, state[k])}, {"wrist.left"})
        self.assertEqual(torch.count_nonzero(state["wrist.left"]), 0)

    def test_retry_clock_finishes_on_time(self):
        for x in (109, 360):
            data = self.sample(x, True)
            _, m = self.s.run(None, data)
            start = 98 if m[0, 27] else 104
            m[0, 0] = start
            data["memory"] = m
            for _ in range(start, 300):
                _, data["memory"] = self.s.run(None, data)
            self.assertEqual(data["memory"][0, 28], 1)
            self.assertEqual(data["memory"][0, 0], 300)

    def test_one_retry_only(self):
        for x, right in [(109, True), (519, False), (360, True), (235, False)]:
            data = self.sample(x, right)
            _, m = self.s.run(None, data)
            relay = m[0, 27] > 0.5
            t = 98 if relay else 104
            m[0, 0] = t
            data["memory"] = m
            _, recover = self.s.run(None, data)
            self.assertEqual(recover[0, 0], 61)
            self.assertEqual(recover[0, 28], 1)
            self.assertTrue((recover[0, 20:23] == 0).all())
            cam = "rw" if right != relay else "lw"
            data[cam][:, 266:315, 317:324] = [240, 182, 25]
            _, hold = self.s.run(None, data)
            self.assertEqual(hold[0, 0], t + 1)
            self.assertEqual(hold[0, 28], 0)
            data[cam].fill(0)
            recover[0, 0] = t
            data["memory"] = recover
            _, again = self.s.run(None, data)
            self.assertEqual(again[0, 0], t + 1)

    def test_wrist_adaptation(self):
        data = self.sample(390, True)
        _, m = self.s.run(None, data)
        m[0, 0] = 213
        data["memory"] = m
        _, original = self.s.run(None, data)
        data["rw"][:, 226:311, 319:325] = [240, 182, 25]
        _, shift = self.s.run(None, data)
        diff = shift - original
        self.assertGreater(np.linalg.norm(diff[0, 23:26]), 1e-6)
        diff[0, 23:26] = 0
        np.testing.assert_array_equal(diff, 0)
        data["memory"][0, 0] = 211
        _, held = self.s.run(None, data)
        self.assertEqual(held[0, 24], 0)

    def test_inputs_change_controls(self):
        # At x=205 the adaptive reach boundary selects a handover.
        actions = []
        for x, right, relay in [(205, True, True), (235, True, False), (205, False, False)]:
            data = self.sample(x, right)
            _, m = self.s.run(None, data)
            self.assertEqual(m[0, 27], relay)
            m[0, 0] = 63
            data["memory"] = m
            a, state = self.s.run(None, data)
            self.assertEqual(state[0, 7], 1)
            moving_right = right != relay
            np.testing.assert_equal(a[0, :6] if moving_right else a[0, 7:13], 0.0)
            self.assertGreater(abs(a[0, 7:13] if moving_right else a[0, :6]).max(), 0.2)
            actions.append(a)
        self.assertGreater(abs(actions[0] - actions[1]).max(), 0.02)
        data = self.sample(290, False)
        _, data["memory"] = self.s.run(None, data)
        data["memory"][0, 0] = 64
        before, _ = self.s.run(None, data)
        data["lw"][:, 201:243, 324:328] = [220, 170, 20]
        after, _ = self.s.run(None, data)
        self.assertGreater(abs(before - after).max(), 1e-5)
