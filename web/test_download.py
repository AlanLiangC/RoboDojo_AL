"""Exercise range handling and integrity checks without external traffic."""

from hashlib import sha1, sha256
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

import httpx

from web.download import transfer, verified
from web.weights import selected


class DownloadTest(unittest.TestCase):
    def setUp(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = folder / "model"
        self.part = folder / "model.part"
        self.report = Mock()
        self.data = b"123456"
        self.digest = sha256(self.data).hexdigest()

    def fetch(self, handler):
        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            return transfer(client, "https://example.org/model", self.path, 6, self.digest, self.report)

    def test_resume_and_skip(self):
        def partial(req):
            self.assertEqual(req.headers["Range"], "bytes=3-5")
            return httpx.Response(206, headers={"Content-Range": "bytes 3-5/6"}, content=self.data[3:])

        self.part.write_bytes(self.data[:3])
        self.assertEqual(self.fetch(partial), 3)
        self.assertEqual(self.path.read_bytes(), self.data)
        self.assertFalse(self.part.exists())
        self.assertEqual(self.fetch(self.fail), 0)
        self.assertTrue(verified(self.path, 6, sha1(b"blob 6\0" + self.data).hexdigest()))

    def test_ignored_range(self):
        self.part.write_bytes(b"000")
        self.assertEqual(self.fetch(lambda r: httpx.Response(200, content=self.data)), 6)
        self.assertEqual(self.path.read_bytes(), self.data)

    def test_corruption_and_wrong_offset(self):
        self.part.write_bytes(b"123")
        with self.assertRaises(ValueError):
            self.fetch(lambda r: httpx.Response(206, headers={"Content-Range": "bytes 2-5/6"}, content=b"3456"))
        self.assertEqual(self.part.read_bytes(), b"123")
        with self.assertRaises(ValueError):
            self.fetch(lambda r: httpx.Response(200, content=b"spoilt"))
        self.assertFalse(self.path.exists())
        self.assertFalse(self.part.exists())

    def test_policy_scope(self):
        rows = selected("ACT", "deposit_coin_random", 1)
        self.assertEqual(len(rows), 2)
        self.assertTrue(any(r[0].endswith("seed_1.ckpt") for r in rows))
        self.assertEqual(rows, selected("ACT", "deposit_coin", 1))
        self.assertTrue(all("deposit_coin" in path for path, _, _ in selected("SmolVLA", "deposit_coin", 0)))
