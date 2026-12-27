"""Offline checks of the CoinIK budget, perception, and X5 command stream."""

import unittest

import numpy as np

from web.coin.arm import solve
from web.coin.model import Model, parameters, plan
from web.coin.vision import plane, rim, wrist


class CoinTest(unittest.TestCase):
    def test_parameters(self):
        w = parameters()
        self.assertLessEqual(sum(t.size for t in w.values()), 2_000_000)
        self.assertTrue(all(np.isfinite(t).all() for t in w.values()))
        self.assertEqual(sum(row[1] + row[2] for row in w["knots"]), 300)

    def test_projection(self):
        xy = plane(np.array([319.5, 239.5]), 0.8)
        np.testing.assert_allclose(xy, [0, -0.41 + 0.508 / np.sqrt(3)])

    def test_wrist_projection(self):
        # A vertical tool over a horizontal coin, with the camera looking
        # 30 degrees off vertical. A centred vertical stripe runs along X.
        image = np.zeros((480, 640, 3), np.uint8)
        pose = np.array([0.1, -0.15, 1.0, 2**-0.5, 0, 2**-0.5, 0])
        obs = {"state": {"left_ee_pose": pose}, "vision": {"cam_left_wrist": {"color": image}}}
        self.assertIsNone(wrist(obs, -1, rim, 0.7854))
        image[230:250, 318:322] = [205, 154, 15]
        x = 0.1 + 0.0509 - (1 - 0.0848 - 0.7854) / np.sqrt(3)
        np.testing.assert_allclose(wrist(obs, -1, rim, 0.7854), [x, -0.15, 0], atol=0.0001)

    def test_no_detection_holds_home(self):
        state = {k + "_arm_joint_state": np.arange(6) / 8 for k in ["left", "right"]}
        image = np.zeros((480, 640, 3), np.uint8)
        model = Model()
        model.update_obs({"state": state, "vision": {"cam_head": {"color": image}}})
        for _ in range(300):
            action = model.get_action()[0]
            for key, joints in state.items():
                np.testing.assert_array_equal(action[key], joints)
        self.assertEqual(model.retries, 5)

    def test_two_arms_and_reach(self):
        # FK from the X5 URDF evaluated independently of the analytical IK.
        from scipy.spatial.transform import Rotation

        for side in (-1, 1):
            target = np.array([-0.23 * side, -0.14, 0.79])
            heading = 0.15
            q = solve(side, target, heading, -side, -side)
            pose = np.array([side * 0.3, -0.45, 0.765])
            R = Rotation.from_euler("z", np.pi / 2)
            for offset, roll, axis, angle in zip(
                [
                    [0, 0, 0.0605],
                    [0.02, 0, 0.04],
                    [-0.264, 0, 0],
                    [0.245, 0, -0.056],
                    [0.06775, 0.0005, -0.0865],
                    [0.02895, 0, 0.0865],
                ],
                [0, 0, np.pi, 0, 0, -np.pi],
                "zyyyzx",
                q,
                strict=True,
            ):
                pose += R.apply(offset)
                R = R * Rotation.from_euler("x", roll) * Rotation.from_euler(axis, angle)
            np.testing.assert_allclose(pose + R.apply([0.15757, 0, 0]), target, atol=1e-6)
            np.testing.assert_allclose(
                R.apply([0, 1, 0]), np.array([-np.sin(heading), np.cos(heading), 0]) * -side, atol=1e-6
            )
        with self.assertRaises(ValueError):
            solve(1, [-2, 0, 1], 0)

    def test_trajectory(self):
        state = {k + "_arm_joint_state": np.zeros(6) for k in ["left", "right"]}
        for sign in [-1, 1]:
            for x in [-0.20, 0.21]:
                m = plan(
                    {"state": state}, parameters(), (np.array([x, -0.135, -0.2]), np.array([sign * 0.35, -0.17, 0.1]))
                )
                self.assertEqual(len(m.path), 300)
                self.assertTrue(np.isfinite(m.path).all())
                np.testing.assert_array_equal(m.path[-1], m.home)
                self.assertTrue(all(np.all((v[:, 6] >= 0) & (v[:, 6] <= 1)) for v in m.path))

    def test_extended_reach(self):
        state = {name + "_arm_joint_state": np.zeros(6) for name in ("left", "right")}
        w = parameters()
        for side in (-1, 1):
            coin = np.array([-0.381 * side, -0.133, 0.04 * side])
            slot = np.array([0.347 * side, -0.167, -0.17 * side])
            with self.assertRaises(ValueError):
                solve(side, [*coin[:2], 0.9], coin[2], -side * w["reach"][-1], -side)
            m = plan({"state": state}, w, (coin, slot))
            self.assertGreater(abs(m.tilt), w["reach"][-1])
            self.assertEqual(len(m.path), 300)
            self.assertLess(np.abs(np.diff(m.path, axis=0)).max(), 0.15)
            np.testing.assert_array_equal(m.path[-1], m.home)

    def test_observation_only(self):
        image = np.zeros((480, 640, 3), np.uint8)
        image[220:250, 465:515] = [247, 176, 167]
        image[231:234, 480:500] = 0
        image[235:239, 243:256] = [200, 150, 20]
        state = {k + "_arm_joint_state": np.zeros(6) for k in ["left", "right"]}
        model = Model()
        model.update_obs({"state": state, "vision": {"cam_head": {"color": image}}})
        action = model.get_action()[0]
        self.assertEqual(set(action), set(state) | {"left_ee_joint_state", "right_ee_joint_state"})
        self.assertEqual(len(model.motion.path), 300)
        model.reset()
        self.assertIsNone(model.motion)

    def test_occlusion_recovery(self):
        image = np.zeros((480, 640, 3), np.uint8)
        state = {k + "_arm_joint_state": np.zeros(6) for k in ["left", "right"]}
        model = Model()
        model.update_obs({"state": state, "vision": {"cam_head": {"color": image}}})
        a = model.get_action()[0]
        self.assertEqual(model.retries, 1)
        self.assertEqual(a["left_ee_joint_state"][0], 1)
        self.assertIsNone(model.motion)
        image[220:250, 465:515] = [247, 176, 167]
        image[231:234, 480:500] = [130, 95, 94]
        image[235:239, 243:256] = [200, 150, 20]
        model.get_action()
        self.assertEqual(len(model.motion.path), 300)
