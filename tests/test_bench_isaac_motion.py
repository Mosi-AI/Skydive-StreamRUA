"""Native X5 action/kinematics checks on CPU. No Isaac, renderer or physics mock score."""

import json
import unittest
from copy import deepcopy
from math import cos, dist, sin

import numpy as np

from streamrua.bench.robodojo.isaac_motion import NativeMotion

# Measured link6 and object poses from the General Pickup 0/3 native reset.
_ZERO = [0.7069999575614929, -4.327419134e-8, -6.000607300e-8, 0.7072135210037231]
_LABELS = {"A": "shampoo", "B": "car"}


def _reset():
    return {
        "step": 0,
        "arms": {
            "left": [-0.2995290756, -0.3522998691, 0.9215000272, *_ZERO],
            "right": [0.3004709482, -0.3522998691, 0.9215000272, *_ZERO],
        },
        "objects": {
            "car_11_1": [
                0.3469733596,
                -0.0785828829,
                0.7830918431,
                0.9997016191,
                -0.0008120330,
                -0.0001590028,
                -0.0244139060,
            ],
            "shampoo_0_6": [
                0.1001450419,
                -0.2962451577,
                0.7896755934,
                -0.7008848190,
                0.7055543661,
                0.0742501095,
                -0.0737592205,
            ],
        },
        "joint_action": {
            "left_arm_joint_state": [0.0] * 6,
            "left_ee_joint_state": [1.0],
            "right_arm_joint_state": [0.0] * 6,
            "right_ee_joint_state": [1.0],
        },
    }


def _multiply(a, b):
    return np.r_[
        a[0] * b[0] - a[1:] @ b[1:],
        a[0] * b[1:] + b[0] * a[1:] + np.cross(a[1:], b[1:]),
    ]


def _axis(q, axis):
    return _multiply(_multiply(q, np.r_[0.0, axis]), q * [1.0, -1.0, -1.0, -1.0])[1:]


def _link6(joints):
    """Independent forward chain from X5A.urdf including the two fixed rotations."""
    x, y, z = np.eye(3)
    p = np.array([0.30, -0.45, 0.765])
    q = np.array(_ZERO) / np.linalg.norm(_ZERO)
    offsets = [
        (0, 0, 0.0605),
        (0.02, 0, 0.04),
        (-0.264, 0, 0),
        (0.245, 0, -0.056),
        (0.06775, 0.0005, -0.0865),
        (0.02895, 0, 0.0865),
    ]
    for i, (offset, angle, axis) in enumerate(zip(offsets, joints, (z, y, y, y, z, x))):
        p += _axis(q, offset)
        if i in (2, 5):
            half = (3.1416 if i == 2 else -3.1416) / 2
            q = _multiply(q, np.r_[cos(half), sin(half) * x])
        q = _multiply(q, np.r_[cos(angle / 2), sin(angle / 2) * axis])
    return np.r_[p, q].tolist()


def _observe(obs, action):
    # Ideal joint tracking to test geometry and command limits only.
    obs["joint_action"] = action
    obs["arms"]["right"] = _link6(action["right_arm_joint_state"])
    obs["step"] += 1


class TestIsaacMotion(unittest.TestCase):
    def test_measured_tool_and_labels(self):
        obs = _reset()
        c = NativeMotion(_LABELS, obs)
        np.testing.assert_allclose(_link6([0.0] * 6), obs["arms"]["right"], atol=1e-7)
        np.testing.assert_allclose(
            c.eef(obs), [0.300424134, -0.197299876, 0.921500031], atol=1e-7
        )
        wp = c.waypoints(obs)
        np.testing.assert_allclose(
            wp["A"], [0.078079676, -0.192569586, 0.940], atol=1e-7
        )
        np.testing.assert_allclose(
            wp["B"], [0.346973360, -0.078582883, 0.940], atol=1e-7
        )
        swapped = NativeMotion({"A": "car", "B": "shampoo"}, obs)
        self.assertEqual(swapped.waypoints(obs), {"A": wp["B"], "B": wp["A"]})
        obs["objects"]["car_11_1"][0] += 0.002
        self.assertAlmostEqual(c.waypoints(obs)["B"][0], wp["B"][0] + 0.002)
        self.assertEqual(c.waypoints(obs)["A"], wp["A"])

    def _step(self, c, obs):
        prev = deepcopy(obs)
        action, done = c.advance(obs)
        self.assertEqual(obs, prev)
        self.assertIs(type(done), bool)
        self.assertEqual(set(action), set(prev["joint_action"]))
        json.dumps(action, allow_nan=False)
        for key, item in action.items():
            self.assertEqual(len(item), 6 if "_arm_" in key else 1)
            if key.startswith("left"):
                self.assertEqual(item, prev["joint_action"][key])
        self.assertTrue(0 <= action["right_ee_joint_state"][0] <= 1)
        q = np.array(action["right_arm_joint_state"])
        self.assertLessEqual(
            np.max(np.abs(q - prev["joint_action"]["right_arm_joint_state"])), 0.300001
        )
        self.assertLess(abs(q[5]), 3.14)
        _observe(obs, action)
        self.assertLessEqual(obs["step"], 200)
        self.assertLess(dist(c.eef(prev), c.eef(obs)), 0.0201)
        return done

    def _finish(self, c, obs, line):
        c.start(line, obs)
        while not self._step(c, obs):
            if line.startswith("APPROACH"):
                self.assertGreater(c.eef(obs)[2], 0.910)
                self.assertEqual(obs["joint_action"]["right_ee_joint_state"], [1.0])
        return c.eef(obs)

    def test_inflight_switch_and_vertical_pick(self):
        obs = _reset()
        c = NativeMotion(_LABELS, obs)
        wp = c.waypoints(obs)
        before = dist(c.eef(obs), wp["A"])
        c.start("APPROACH A", obs)
        while before - dist(c.eef(obs), wp["A"]) < 0.010:
            self.assertFalse(self._step(c, obs))
        self.assertLess(obs["step"], 12)
        reached = self._finish(c, obs, "APPROACH B")
        np.testing.assert_allclose(reached, wp["B"], atol=0.00001)
        grip = self._finish(c, obs, "GRASP B")
        np.testing.assert_allclose(grip[:2], wp["B"][:2], atol=0.00001)
        self.assertGreater(grip[2] - 0.00257, 0.765)
        self.assertLess(grip[2], obs["objects"]["car_11_1"][2])
        # The positive jaw axis follows the short dimension of the car.
        axis = _axis(np.array(obs["arms"]["right"][3:]), [0, 1, 0])
        self.assertGreater(axis @ np.array([0.0488, 0.9988, 0]), 0.999)
        closing = obs["joint_action"]["right_ee_joint_state"]
        self.assertLess(closing[0] * 0.054 - 0.010, 0.017)
        raised = self._finish(c, obs, "LIFT B")
        self.assertEqual(obs["joint_action"]["right_ee_joint_state"], closing)
        np.testing.assert_allclose(raised, np.array(grip) + [0, 0, 0.143], atol=0.00001)
        self.assertLess(obs["step"], 140)

    def test_restart_from_measurement_and_late_hold(self):
        obs = _reset()
        c = NativeMotion(_LABELS, obs)
        c.start("APPROACH A", obs)
        for _ in range(12):
            self.assertFalse(self._step(c, obs))
        obs["joint_action"]["right_arm_joint_state"][1] -= 0.09
        obs["arms"]["right"] = _link6(obs["joint_action"]["right_arm_joint_state"])
        c.start("APPROACH B", obs)
        q0 = np.array(obs["joint_action"]["right_arm_joint_state"])
        self.assertFalse(self._step(c, obs))
        self.assertLess(
            np.max(np.abs(q0 - obs["joint_action"]["right_arm_joint_state"])), 0.01
        )
        while not self._step(c, obs):
            pass
        obs["step"] = 110
        result = self._finish(c, obs, "APPROACH A")
        np.testing.assert_allclose(result, c.waypoints(obs)["A"], atol=0.00001)
        self._finish(c, obs, "GRASP A")
        self._finish(c, obs, "LIFT A")
        self.assertLessEqual(obs["step"], 200)

    def test_reject_invalid_sequence_and_exhausted_budget(self):
        obs = _reset()
        c = NativeMotion(_LABELS, obs)
        with self.assertRaises(RuntimeError):
            c.advance(obs)
        for line in ("END", "APPROACH C", "GRASP A", "LIFT B", "APPROACH A\nGRASP A"):
            with self.assertRaises(ValueError):
                c.start(line, obs)
        c.start("APPROACH B", obs)
        with self.assertRaises(ValueError):
            c.start("GRASP B", obs)
        obs["step"] = 200
        with self.assertRaises(RuntimeError):
            c.advance(obs)
        with self.assertRaises(RuntimeError):
            c.start("APPROACH B", obs)
