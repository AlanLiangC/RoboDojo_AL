"""HTTP smoke tests using a temporary run directory and a real cancellable child."""

from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from web import server

CONFIG = dict(benchmark="RoboTwin", task="click_bell", policy="expert", suite="demo_clean", seed=100000, episodes=1)
HEADERS = {"X-Eval-Console": "1"}


class ConsoleTest(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.object(server, "RUNS", Path(directory)))
        self.client = self.enterContext(TestClient(server.app))

    def test_catalog_and_validation(self):
        benchmarks = self.client.get("/api/catalog").json()["benchmarks"]
        self.assertIn("adaptive", benchmarks["RoboDojo"]["tasks"]["deposit_coin"])
        self.assertNotIn("adaptive", benchmarks["RoboDojo"]["tasks"]["align_blocks"])
        self.assertIn("adaptive", self.client.get("/api/catalog").json()["builtins"])
        self.assertIn("coupled", benchmarks["RoboDojo"]["tasks"]["deposit_coin"])
        self.assertNotIn("coupled", benchmarks["RoboDojo"]["tasks"]["align_blocks"])
        self.assertIn("blackbox", benchmarks["RoboDojo"]["tasks"]["deposit_coin"])
        self.assertNotIn("blackbox", benchmarks["RoboDojo"]["tasks"]["align_blocks"])
        self.assertIn("dojonetg", benchmarks["RoboDojo"]["tasks"]["deposit_coin"])
        self.assertNotIn("dojonetg", benchmarks["RoboDojo"]["tasks"]["align_blocks"])
        self.assertIn("dojonet", benchmarks["RoboDojo"]["tasks"]["deposit_coin"])
        self.assertNotIn("dojonet", benchmarks["RoboDojo"]["tasks"]["align_blocks"])
        self.assertIn("coinik", benchmarks["RoboDojo"]["tasks"]["deposit_coin"])
        self.assertNotIn("coinik", benchmarks["RoboDojo"]["tasks"]["align_blocks"])
        request = dict(benchmark="RoboDojo", task="deposit_coin", suite="arx_x5", seed=0, episodes=1, policy="coinik")
        for policy in ("coinik", "dojonet", "dojonetg", "blackbox", "coupled", "adaptive"):
            for change in [dict(task="align_blocks"), dict(fetch=True)]:
                invalid = dict(request, policy=policy) | change
                self.assertEqual(self.client.post("/api/jobs", json=invalid, headers=HEADERS).status_code, 422)
        self.assertIn("act", benchmarks["RoboDojo"]["tasks"]["deposit_coin"])
        self.assertIn("nearest", benchmarks["RoboTwin"]["tasks"]["click_bell"])
        self.assertEqual(self.client.post("/api/jobs", json=CONFIG).status_code, 403)
        for bad in [dict(task="../arbitrary"), dict(policy="act"), dict(episodes=0), dict(seed=-1), dict(extra=True)]:
            response = self.client.post("/api/jobs", json=CONFIG | bad, headers=HEADERS)
            self.assertEqual(response.status_code, 422)
        oversized = dict(benchmark="RoboDojo", task="hang_mugs", policy="act", suite="arx_x5", seed=0, episodes=26)
        self.assertEqual(self.client.post("/api/jobs", json=oversized, headers=HEADERS).status_code, 422)
        self.assertEqual(self.client.get("/api/jobs").json(), [])

    def test_vpp2_release_and_submission(self):
        models = {p["id"]: p for p in self.client.get("/api/policies?task=deposit_coin&seed=2").json()}
        release = models["vpp2"]
        self.assertEqual(release["release"], "joint2b_s100000")
        self.assertEqual(release["action"], "ee")
        self.assertEqual((release["officialSeed"], release["seed"], release["seeds"]), (1, 2, [0, 1, 2]))
        self.assertFalse(models["VPP2_preview"]["integrated"])
        data = dict(task="deposit_coin", policy="vpp2", seed=1)
        config = dict(benchmark="RoboDojo", suite="arx_x5", episodes=1, **data)
        with patch.object(server, "submit", return_value={}) as submit:
            self.assertEqual(self.client.post("/api/downloads", json=data, headers=HEADERS).status_code, 201)
            self.assertEqual(submit.call_args.args[1], "download")
            status = self.client.post("/api/jobs", json=config, headers=HEADERS).status_code
            self.assertEqual(status, 201 if release["runnable"] else 422)
            if release["runnable"]:
                self.assertEqual(submit.call_args.args[1], "eval")
            preview = config | dict(policy="VPP2_preview")
            self.assertEqual(self.client.post("/api/jobs", json=preview, headers=HEADERS).status_code, 422)

    def test_cancel_and_media(self):
        popen = subprocess.Popen

        def sleeper(args, **kwargs):
            return popen([sys.executable, "-c", "import time; time.sleep(60)"], **kwargs)

        with patch.object(server.subprocess, "Popen", sleeper):
            response = self.client.post("/api/jobs", json=CONFIG, headers=HEADERS)
            self.assertEqual(response.status_code, 201)
            job = response.json()["id"]
            url = "/api/jobs/" + job
            self.assertEqual(self.client.post("/api/jobs", json=CONFIG, headers=HEADERS).status_code, 409)
            self.assertEqual(self.client.get(url + "/config.json").status_code, 404)
            self.assertEqual(self.client.get(url + "/live.jpg").status_code, 404)
            folder = server.RUNS / job
            (folder / "live.jpg").write_bytes(b"preview")
            self.assertEqual(self.client.get(url + "/live.jpg").content, b"preview")
            (folder / "1.mp4").write_bytes(b"movie")
            video = self.client.get(url + "/1.mp4", headers={"Range": "bytes=0-1"})
            self.assertEqual((video.status_code, video.content), (206, b"mo"))
            self.assertEqual(self.client.post(url + "/stop", headers=HEADERS).status_code, 200)
            for _ in range(100):
                if self.client.get(url).json()["state"] != "running":
                    break
                time.sleep(0.03)
            self.assertEqual(self.client.get("/api/jobs").json()[0]["state"], "cancelled")

    def test_policy_index_and_download(self):
        policies = self.client.get("/api/policies?task=deposit_coin&seed=1").json()
        models = {p["id"]: p for p in policies}
        self.assertEqual(len(models), self.client.get("/api/catalog").json()["count"])
        self.assertTrue(models["act"]["runnable"])
        self.assertEqual(models["fastwam"]["seed"], 0)
        self.assertFalse(models["Pi_0"]["runnable"])
        self.assertEqual(self.client.get("/api/policies?task=../anything").status_code, 422)
        data = dict(policy="act", task="deposit_coin", seed=1)
        self.assertEqual(self.client.post("/api/downloads", json=data).status_code, 403)
        for override in [
            dict(policy="../file"),
            dict(policy="zero"),
            dict(seed=3),
            dict(task=".."),
            dict(url="invalid"),
        ]:
            r = self.client.post("/api/downloads", json=data | override, headers=HEADERS)
            self.assertEqual(r.status_code, 422)
        with patch.object(server, "submit", return_value={"mode": "download"}) as submit:
            r = self.client.post("/api/downloads", json=data, headers=HEADERS)
            self.assertEqual(r.status_code, 201)
            config, mode = submit.call_args.args
            self.assertTrue(config.fetch)
            self.assertEqual(mode, "download")
            self.assertEqual(config.policy, "act")
