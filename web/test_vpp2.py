"""Lightweight VPP2 checks. Only the placement test needs the inference environment."""

from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from web import vpp2_assets as assets
from web.weights import INDEX, selected


class VPP2Test(unittest.TestCase):
    def test_pinned_bundle(self):
        pinned = {Path(path).name: (size, digest) for path, size, digest in INDEX["weights"]["VPP2"]}
        release = {
            Path(path).name: (size, digest)
            for path, size, digest in assets.FILES
            if path.startswith(assets.BUNDLE + "/")
        }
        self.assertEqual(release, pinned)
        self.assertEqual(len(assets.FILES), 14)
        for seed in range(3):
            self.assertEqual(selected("VPP2", "deposit_coin", seed), assets.FILES)
        self.assertFalse(selected("VPP2", "deposit_coin", 3))

    def test_no_download_for_complete_bundle(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        manifest = json.dumps(dict(step=100000, inference=assets.INFERENCE)).encode()
        name = assets.BUNDLE + "/manifest.json"
        target = folder / name
        target.parent.mkdir()
        part = target.with_suffix(".json.part")
        part.write_bytes(manifest[:3])
        self.enterContext(patch.object(assets, "BASE", folder))
        self.enterContext(patch.object(assets, "FILES", [(name, len(manifest), sha256(manifest).hexdigest())]))
        self.enterContext(patch.object(assets, "TOTAL", len(manifest)))
        self.assertEqual(assets.remaining(partial=True), len(manifest) - 3)
        target.write_bytes(manifest)
        with patch.object(assets.subprocess, "Popen") as spawn:
            assets.prepare(folder, dict(seed=2))
            spawn.assert_not_called()
        report = json.loads((folder / "weights.json").read_text())
        self.assertEqual(report["downloadBytes"], 0)
        self.assertEqual(report["inference"]["seed"], 2)
        self.assertEqual(report["officialSeed"], 1)
        target.write_bytes(b"!" * len(manifest))
        with self.assertRaises(ValueError):
            assets.validate()

    @unittest.skipUnless(importlib.util.find_spec("torch"), "run with .runtime/vpp2/bin/python")
    def test_deployment_config(self):
        from web.policy import model_config

        cfg = dict(policy="vpp2", task="deposit_coin", seed=1)
        with patch.object(assets, "validate", return_value={"inference": assets.INFERENCE}):
            model = model_config(Path("."), cfg, 0)
        self.assertEqual(model["deployment_adapter"], "robodojo_ee16")
        self.assertEqual((model["action_type"], model["action_dim"], model["mixed_precision"]), ("ee", 16, "bf16"))
        self.assertEqual((model["seed"], model["action_horizon"], model["replan_steps"]), (1, 32, 24))
        self.assertEqual((model["num_inference_steps"], model["sigma_shift"], model["history_stride"]), (10, 1, 25))
        self.assertEqual(Path(model["wan_model_dir"]), assets.BASE / assets.WAN)
        for key, path in (
            ("checkpoint_path", "action.pt"),
            ("video_checkpoint_path", "video.pt"),
            ("dataset_stats_path", "dataset_stats.json"),
        ):
            self.assertEqual(Path(model[key]), assets.BASE / assets.BUNDLE / path)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "run with .runtime/vpp2/bin/python")
    def test_streamed_matches_eager(self):
        import copy

        import torch
        from torch import nn

        from web.vpp2_runtime import place_model

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        model = nn.Module()
        for name in ("text_encoder", "video_expert"):
            expert = nn.Module()
            expert.blocks = nn.ModuleList([nn.Sequential(nn.Linear(4, 4), nn.LayerNorm(4)) for _ in range(2)])
            setattr(model, name, expert)
        model.mot = model.video_expert
        eager = copy.deepcopy(model).eval().to(device)
        place_model(model, device)
        x = torch.randn(2, 4, device=device)
        with torch.inference_mode():
            for block, baseline in zip(model.text_encoder.blocks, eager.text_encoder.blocks, strict=True):
                self.assertTrue(torch.equal(block(x), baseline(x)))
            self.assertTrue(torch.equal(model.mot.blocks[1][0](x), eager.mot.blocks[1][0](x)))
        self.assertIs(model.video_expert, model.mot)
        self.assertTrue(all(p.device.type == "cpu" for p in model.parameters()))


if __name__ == "__main__":
    unittest.main()
