"""SGR is available only for the supported task and locally installed checkpoints."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from web import dojo, server
from web.common import SGR_FASTWAM, SGR_POLICIES, save


class SgrConsoleTest(unittest.TestCase):
    def test_renderer_follows_cuda_device(self):
        with patch.dict("os.environ", {}, clear=True):
            self.assertEqual(dojo.renderer_gpu("5"), 5)
            self.assertEqual(dojo.renderer_gpu("0"), 0)
            self.assertEqual(dojo.renderer_gpu("GPU-uuid"), 0)
        with patch.dict("os.environ", {"VULKAN_GPU": "2"}):
            self.assertEqual(dojo.renderer_gpu("5"), 2)

    def setUp(self):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.run_dir = directory / "jobs"
        self.enterContext(patch.object(server, "RUNS", self.run_dir))
        self.weights = directory / "weights"
        self.weights.mkdir()
        for name in ("world", "actor"):
            (self.weights / (name + ".safetensors")).touch()
        self.enterContext(patch.object(server, "SGR_CHECKPOINT", self.weights))
        self.cfg = dict(benchmark="RoboDojo", task="deposit_coin", suite="arx_x5", seed=0, episodes=1)
        self.headers = {"X-Eval-Console": "1"}

    def test_registry(self):
        with patch.object(server, "source", return_value="shared"), patch.object(server, "usable", return_value=True):
            with TestClient(server.app) as client, patch.object(server, "submit", return_value={}) as submit:
                catalog = client.get("/api/catalog").json()
                tasks = catalog["benchmarks"]["RoboDojo"]["tasks"]
                for policy in SGR_POLICIES:
                    self.assertIn(policy, tasks["deposit_coin"])
                    self.assertIn(policy, catalog["builtins"])
                    self.assertNotIn(policy, tasks["align_blocks"])
                    config = dict(self.cfg, policy=policy)
                    response = client.post("/api/jobs", json=config, headers=self.headers)
                    self.assertEqual(response.status_code, 201)
                    self.assertEqual(submit.call_args.args[0].policy, policy)
                    for invalid in [dict(fetch=True), dict(task="align_blocks"), dict(seed=3)]:
                        response = client.post("/api/jobs", json=config | invalid, headers=self.headers)
                        self.assertEqual(response.status_code, 422)
        with patch.object(server, "source", return_value="remote"):
            available = server.catalog()["RoboDojo"]["tasks"]["deposit_coin"]
            self.assertIn("sgr", available)
            self.assertFalse(SGR_FASTWAM.intersection(available))
        (self.weights / "world.safetensors").unlink()
        available = server.catalog()["RoboDojo"]["tasks"]["deposit_coin"]
        self.assertFalse(set(SGR_POLICIES).intersection(available))

    def test_decisions_are_scoped_to_sgr(self):
        folder = self.run_dir / ("ab" * 8)
        folder.mkdir(parents=True)
        save(folder / "config.json", dict(self.cfg, policy="sgr_miss"))
        self.assertEqual(server.summary(folder)["decisions"], [])
        events = [dict(episode=1, step=104, decision="retry", retry=0.78, carry=0.04)]
        save(folder / "decisions.json", events)
        self.assertEqual(server.summary(folder)["decisions"], events)
        save(folder / "config.json", dict(self.cfg, policy="adaptive"))
        self.assertNotIn("decisions", server.summary(folder))

    def test_multitask_weights_discovered_on_refresh(self):
        import hashlib

        directories = {mode: self.weights / mode for mode in ("bc", "joint")}
        for directory in directories.values():
            directory.mkdir()
        self.enterContext(patch("web.sgr_general.directory", side_effect=directories.get))
        with TestClient(server.app) as client, patch.object(server, "submit", return_value={}):

            def tasks():
                return client.get("/api/catalog").json()["benchmarks"]["RoboDojo"]["tasks"]

            self.assertNotIn("sgr_bc", tasks()["push_T"])
            for mode in ("bc", "joint"):
                directory = directories[mode]
                blob = (mode + "_manifest_test").encode()
                (directory / "policy.safetensors").write_bytes(blob)
                save(
                    directory / "policy.json",
                    dict(
                        format="sgr-independent-v1",
                        step=1,
                        config=dict(horizon=24),
                        mode=mode,
                        weights_sha256=hashlib.sha256(blob).hexdigest(),
                    ),
                )
                if mode == "bc":
                    self.assertIn("sgr_bc", tasks()["stack_blocks"])
                    self.assertNotIn("sgr_general", tasks()["stack_blocks"])
            active = tasks()
            for task in ("push_T", "press_by_number", "stack_blocks", "pour_balls_into_vase"):
                for policy in ("sgr_general", "sgr_general_first", "sgr_bc"):
                    self.assertIn(policy, active[task])
                    payload = dict(self.cfg, task=task, policy=policy)
                    self.assertEqual(client.post("/api/jobs", json=payload, headers=self.headers).status_code, 201)
                    self.assertEqual(
                        client.post("/api/jobs", json=payload | {"fetch": True}, headers=self.headers).status_code, 422
                    )
            (directories["joint"] / "policy.safetensors").write_bytes(b"wrong weights")
            self.assertNotIn("sgr_general", tasks()["stack_blocks"])
            self.assertIn("sgr_bc", tasks()["stack_blocks"])
