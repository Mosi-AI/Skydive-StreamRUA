"""Native RGB-D contract tests. Synthetic inputs, no renderer or model."""

from __future__ import annotations

import json
import math
import socket
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np

from streamrua.actions import dojo_isaac as dojo
from streamrua.actions.base import Move
from streamrua.actions.isaac_audit import validate
from streamrua.bench.robodojo import isaac_protocol as ipc
from tools import bench_native_frame as native


def _product(a, b):
    return np.r_[
        a[0] * b[0] - a[1:] @ b[1:],
        a[0] * b[1:] + b[0] * a[1:] + np.cross(a[1:], b[1:]),
    ]


def _turn(q, axis, angle):
    return _product(q, np.r_[math.cos(angle / 2), axis * math.sin(angle / 2)])


def _forward(joints):
    """Independent X5A.urdf forward calculation with a slightly rotated root."""
    x, y, z = np.eye(3)
    q = _turn(np.array([1.0, 0, 0, 0]), z, math.pi / 2 + 0.000302)
    p = np.array([0.30, -0.45, 0.765])
    links = (
        ([0, 0, 0.0605], 0, z),
        ([0.020, 0, 0.040], 0, y),
        ([-0.264, 0, 0], 3.1416, y),
        ([0.245, 0, -0.056], 0, y),
        ([0.06775, 0.0005, -0.0865], 0, z),
        ([0.02895, 0, 0.0865], -3.1416, x),
    )
    for (offset, tilt, axis), angle in zip(links, joints, strict=True):
        pure = _product(q, np.r_[0.0, offset])
        p += _product(pure, q * [1, -1, -1, -1])[1:]
        q = _turn(_turn(q, x, tilt), axis, angle)
    return [*p.tolist(), *q.tolist()]


def _camera():
    # Perfect pinhole above a synthetic tabletop. One rectangular 40 mm step.
    return {
        "intrinsic_matrix": [[300, 0, 320], [0, 300, 240], [0, 0, 1]],
        "extrinsic_matrix": [
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 1.365],
            [0, 0, 0, 1],
        ],
        "depth": ipc.DEPTH_FORMAT,
    }


def _depth():
    plane = np.full((480, 640), 0.6, dtype="<f4")
    plane[140:160, 240:280] = 0.56
    return plane


class _Feedback:
    """Echo commands as measured joints for geometry tests, never award physics success."""

    def __init__(self):
        self.depth = _depth().tobytes()
        self.rgb = bytes(range(256)) * (ipc.RGB_BYTES // 256)
        self.sent = []
        self.closed = False
        self.arm = [0.0] * 6
        self.drive = 1.0
        self.target = None
        self.terminal = False
        self.success = None
        names = ["shampoo_77", "car_91"] + [f"other_{n}" for n in range(9)]
        self.objects = {
            name: [i / 100, -0.15, 0.792, 1.0, 0.0, 0.0, 0.0]
            for i, name in enumerate(names)
        }

    def request(self, op, action=None, *, score_target=None):
        self.sent.append((op, deepcopy(action), score_target))
        if op == "reset":
            self.target = next(
                n for n in self.objects if n.startswith(score_target + "_")
            )
        else:
            ipc.check_action(action)
            self.arm = action["right_arm_joint_state"].copy()
            self.drive = action["right_ee_joint_state"][0]
        step = len(self.sent) - 1
        return {
            "layout_sha256": native.LAYOUT_SHA256,
            "step": step,
            "sim_steps": 842 + 10 * step,
            "dispatcher_time": 3.7 + step / 25,
            "target": self.target,
            "terminal": self.terminal,
            "success": self.success,
            "objects": deepcopy(self.objects),
            "arms": {"right": _forward(self.arm)},
            "joint_action": {
                "right_arm_joint_state": self.arm.copy(),
                "right_ee_joint_state": [self.drive],
                "left_arm_joint_state": [0.01] * 6,
                "left_ee_joint_state": [0.74],
            },
            "fingers": {"right": [0.054 * self.drive - 0.010] * 2},
            "cam_head": _camera(),
        }, self.rgb

    def close(self):
        self.closed = True


class NumericIsaacTests(unittest.TestCase):
    def make(self, target="car", *, shifted=False):
        wire = _Feedback()
        if shifted:
            for p in wire.objects.values():
                p[:3] = [0.432, 0.123, 0.818]
        with patch.object(dojo, "Connection", return_value=wire) as ctor:
            env = dojo.create(1, Path("."), score_target=target)
            ctor.assert_called_once_with(depth=True)
        self.addCleanup(env.close)
        return env, wire

    def test_reset_camera_and_state(self):
        env, wire = self.make()
        self.assertEqual(wire.sent, [("reset", None, "car")])
        self.assertTrue(env.info["native"])
        self.assertEqual(env.info["hz"], 25)
        self.assertEqual(set(env.instructions), {"A", "B"})
        self.assertIn("shampoo", env.instructions["A"])
        self.assertIn("car", env.instructions["B"])
        self.assertEqual(env.step, 0)
        self.assertEqual(env.frame().mode, "RGB")
        self.assertEqual(env.image().tobytes(), wire.rgb)
        self.assertEqual(env.frame().tobytes(), wire.rgb)
        state = env.state()
        json.dumps([env.info, env.instructions, state, env.score("B")], allow_nan=False)
        self.assertIsNone(state["action"])
        self.assertFalse(env.score("B")["passed"])
        np.testing.assert_allclose(state["eef"], [0.300427, -0.2073, 0.1565], atol=2e-6)
        for k in "AB":
            obj = state["objects"][k]
            self.assertAlmostEqual(obj["pos"][2], 0.027)
            self.assertAlmostEqual(
                state["distances"][k], math.dist(state["eef"][:2], obj["pos"][:2])
            )
        text = env.observe()
        for secret in (*wire.objects, "shampoo", "toy car", "MOVE "):
            self.assertNotIn(secret, text)
        self.assertIn("240,140", text)
        self.assertIn("40", text)
        wire.depth = np.full((480, 640), 0.6, dtype="<f4").tobytes()
        self.assertNotIn("240,140", env.observe())
        self.assertEqual(len(wire.sent), 1)
        env.close()
        self.assertTrue(wire.closed)

    def test_duration_tcp_jaw_and_signed_heading(self):
        env, wire = self.make()
        moves = [
            Move(190, -158, 126, 47, 78, 14),
            Move(218, -183, 88, -104, 34, 9),
            Move(218, -183, 88, -104, 0, 1),
            Move(218, -183, 88, -104, 100, 5),
        ]
        for move in moves:
            start = env.step
            env.start(move)
            self.assertEqual(env.step, start)
            for i in range(move.ticks):
                self.assertEqual(env.tick(), i + 1 == move.ticks)
                state = env.state()
                self.assertEqual(state["step"], start + i + 1)
                self.assertEqual(state["action"], wire.sent[-1][1])
                self.assertEqual(state["action"]["left_arm_joint_state"], [0.01] * 6)
                self.assertEqual(state["action"]["left_ee_joint_state"], [0.74])
                self.assertIsNone(wire.sent[-1][2])
            np.testing.assert_allclose(
                np.array(state["eef"]) * 1000, [move.x, move.y, move.z], atol=0.01
            )
            self.assertAlmostEqual(state["yaw"], move.yaw, delta=0.002)
            self.assertAlmostEqual(state["width"], 0.088 * move.grip / 100)
            self.assertRaises(RuntimeError, env.tick)
        self.assertEqual(len(wire.sent), 1 + sum(m.ticks for m in moves))

    def test_interrupt_from_feedback_and_reject_unreachable_without_step(self):
        env, wire = self.make()
        env.start(Move(142, -200, 120, 53, 68, 40))
        for _ in range(8):
            self.assertFalse(env.tick())
        current = np.array(env.state()["joints"]["right_arm_joint_state"])
        self.assertGreater(np.linalg.norm(current), 0)
        env.start(Move(370, -133, 140, 91, 35, 12))
        with self.assertRaises(ValueError):
            env.start(Move(-190, 59, 350, 91, 35, 30))
        self.assertEqual(env.step, 8)
        self.assertFalse(env.tick())
        next_q = np.array(wire.sent[-1][1]["right_arm_joint_state"])
        self.assertLess(np.max(abs(next_q - current)), 0.10)
        for _ in range(10):
            self.assertFalse(env.tick())
        self.assertTrue(env.tick())
        np.testing.assert_allclose(
            env.state()["eef"], [0.370, -0.133, 0.140], atol=1e-5
        )
        self.assertEqual(len(wire.sent), 21)

    def test_numeric_path_and_camera_are_independent_of_truth_and_scoring(self):
        first, a = self.make()
        second, b = self.make("shampoo", shifted=True)
        self.assertNotEqual(first.state()["objects"], second.state()["objects"])
        self.assertEqual(first.observe(), second.observe())
        self.assertNotEqual(a.sent[0], b.sent[0])
        for env in (first, second):
            env.start(Move(310, -170, 162, 33, 41, 4))
            for _ in range(4):
                env.tick()
        self.assertEqual(a.sent[1:], b.sent[1:])
        self.assertEqual(first.image().tobytes(), second.image().tobytes())
        self.assertEqual(first.observe(), second.observe())

    def test_strict_lift_competing_peak_and_native_termination(self):
        for target, label, height, other, success, passed in (
            ("car", "B", 0.101, 0.049, True, True),
            ("shampoo", "A", 0.102, 0, True, True),
            ("car", "B", 0.099, 0, True, False),
            ("car", "B", 0.102, 0.051, True, False),
            ("shampoo", "A", 0.101, 0, False, False),
            ("car", "A", 0.104, 0, True, False),
        ):
            with self.subTest(
                target=target, label=label, height=height, other=other, success=success
            ):
                env, wire = self.make(target)
                env.start(Move(245, -165, 120, 32, 50, 8))
                wire.objects["other_1"][2] += other
                self.assertFalse(env.tick())
                wire.objects["other_1"][2] -= other
                wire.objects[env.state()["objects"][label]["name"]][2] += height
                wire.terminal = True
                wire.success = success
                self.assertTrue(env.tick())
                evidence = env.score(label)
                self.assertEqual(evidence["passed"], passed)
                self.assertAlmostEqual(evidence["lift_m"], height)
                self.assertAlmostEqual(evidence["other_peak_lift_m"], other)
                self.assertTrue(env.state()["terminal"])
                self.assertRaises(RuntimeError, env.tick)
                self.assertRaises(
                    RuntimeError, env.start, Move(0, -170, 120, 75, 50, 5)
                )
                self.assertEqual(len(wire.sent), 3)

    def test_invalid_scoring_target_rejected_before_connecting(self):
        with patch.object(dojo, "Connection") as ctor:
            self.assertRaises(ValueError, dojo.create, 0, Path("."), score_target="A")
            ctor.assert_not_called()


class CameraAndProtocolTests(unittest.TestCase):
    def test_pinhole_pixel_centres_and_table_z_from_tilted_camera(self):
        a = math.pi / 6
        c, s = math.cos(a), math.sin(a)
        camera = _camera()
        camera["extrinsic_matrix"] = [
            [1, 0, 0, 0],
            [0, c, -s, -0.41],
            [0, s, c, 1.308],
            [0, 0, 0, 1],
        ]
        k, r, eye = dojo._camera(camera)
        v = np.arange(480)[:, None]
        depth = np.broadcast_to(
            0.543 / (c + s * (v + 0.5 - 240) / 300), (480, 640)
        ).copy()
        depth[2, 4] = np.inf
        depth[5, 9] = 0
        cloud = dojo._cloud(depth, k, r, eye)
        self.assertTrue(np.isnan(cloud[2, 4]).all())
        self.assertTrue(np.isnan(cloud[5, 9]).all())
        self.assertLess(np.nanmax(abs(cloud[:, :, 2])), 1e-9)
        self.assertGreater(cloud[120, 320, 0], cloud[120, 319, 0])
        self.assertGreater(cloud[120, 320, 1], cloud[121, 320, 1])
        self.assertRaises(ValueError, dojo._cloud, np.zeros_like(depth), k, r, eye)

    def test_rgbd_is_lossless_and_incomplete_depth_does_not_commit(self):
        calibration, depth = native.head_depth(dict(_camera(), depth=_depth()))
        calibration["depth"] = ipc.DEPTH_FORMAT
        self.assertEqual(depth.tobytes(), _depth().tobytes())
        self.assertRaises(
            ValueError, native.head_depth, dict(_camera(), depth=depth[:-1])
        )
        self.assertRaises(
            ValueError, native.head_depth, dict(_camera(), depth=depth.astype("uint16"))
        )
        rgb = bytes(range(256)) * (ipc.RGB_BYTES // 256)
        # Abstract AF_UNIX name, independent of any running Isaac instance.
        with socket.socket(socket.AF_UNIX) as listener, ThreadPoolExecutor(1) as pool:
            listener.bind("")
            listener.listen(1)
            listener.settimeout(3)
            name = listener.getsockname().decode("ascii")
            with (
                closing(ipc.Connection(name, timeout=3, depth=True)) as client,
                listener.accept()[0] as peer,
            ):
                peer.settimeout(3)
                job = pool.submit(client.request, "reset", score_target="shampoo")
                request = ipc.receive(peer)
                self.assertEqual(request["score_target"], "shampoo")
                self.assertEqual(request["v"], ipc.RGBD_VERSION)
                ipc.send(
                    peer, {"v": ipc.RGBD_VERSION, "step": 0, "cam_head": calibration}
                )
                peer.sendall(rgb + depth.tobytes())
                self.assertEqual(job.result(3)[1], rgb)
                self.assertEqual(client.depth, depth.tobytes())
                self.assertRaises(ValueError, client.request, "step", grasp="car")
                self.assertRaises(
                    ValueError, client.request, "step", score_target="car"
                )
                action = {k: [0.0] * n for k, n in ipc.JOINTS.items()}
                job = pool.submit(client.request, "step", action)
                request = ipc.receive(peer)
                self.assertEqual(request["action"], action)
                self.assertNotIn("score_target", request)
                self.assertNotIn("grasp", request)
                ipc.send(
                    peer, {"v": ipc.RGBD_VERSION, "step": 1, "cam_head": calibration}
                )
                peer.sendall(rgb + bytes(ipc.DEPTH_BYTES - 1))
                peer.shutdown(socket.SHUT_WR)
                with self.assertRaises(EOFError):
                    job.result(3)
                self.assertEqual(client.step, 0)
                self.assertEqual(client.depth, depth.tobytes())


class IsaacAuditTests(unittest.TestCase):
    """Small synthetic ledgers. No model, rendering or physics are implied."""

    def episode(self, key="B", result="lift"):
        wire = _Feedback()
        target = {"A": "shampoo", "B": "car"}[key]
        with patch.object(dojo, "Connection", return_value=wire):
            env = dojo.create(0, Path("."), score_target=target)
        self.addCleanup(env.close)
        steps = [
            {
                "frame": 0,
                "owner": 0,
                "requested": 0,
                "seq": None,
                "index": None,
                "line": None,
                "done": False,
                "state": env.state(),
            }
        ]

        def run(line, seq, owner, count, *, index=0, finish=None):
            env.start(Move.parse(line, env.info["limits"]))
            for i in range(count):
                if finish == "lift":
                    wire.objects[wire.target][2] += 0.013
                if i == count - 1 and finish in ("timeout", "lift", "distractor"):
                    if finish == "distractor":
                        wire.objects["other_8"][2] += 0.051
                    wire.terminal = True
                    wire.success = finish == "lift"
                done = env.tick()
                steps.append(
                    {
                        "frame": env.step,
                        "owner": owner,
                        "requested": owner,
                        "seq": seq,
                        "index": index,
                        "line": line,
                        "done": done,
                        "state": env.state(),
                    }
                )

        if result == "timeout":
            run("MOVE 180 -200 130 32 100 120", 1, 1, 120)
            run("MOVE 170 -210 135 35 100 90", 2, 1, 80, finish=result)
        else:
            run("MOVE 180 -200 130 32 100 12", 1, 1, 3)
            steps[-1]["requested"] = 2
            run("MOVE 295 -181 146 -71 80 5", 3, 2, 5)
            run("MOVE 295 -181 43 -71 55 6", 4, 2, 6)
            run("MOVE 295 -181 147 -71 55 8", 4, 2, 8, index=1, finish=result)
        return steps, env.score(key)

    def test_original_reverse_and_unscored(self):
        for key in ("A", "B"):
            steps, score = self.episode(key)
            self.assertTrue(score["passed"])
            validate(steps, score, key)
            validate(steps, None, None)
            self.assertRaises(
                ValueError, validate, steps, score, "B" if key == "A" else "A"
            )
        for outcome in ("distractor", "incomplete"):
            steps, score = self.episode("A", outcome)
            self.assertFalse(score["passed"])
            validate(steps, score, "A")

    def test_two_hundredth_tick_terminates_even_mid_move(self):
        steps, score = self.episode(result="timeout")
        self.assertEqual(len(steps), 201)
        validate(steps, score, "B")
        self.assertRaises(ValueError, validate, steps + [steps[-1]], score, "B")
        self.assertRaises(ValueError, validate, steps[:-1], None, None)
        steps[-1]["state"].update(terminal=False, success=None)
        self.assertRaises(ValueError, validate, steps, None, None)

    def test_native_height_thresholds_are_strict(self):
        steps, score = self.episode(result="incomplete")
        # Use zero reference heights to represent both exact thresholds
        # without cancellation error in the synthetic measurements.
        for row in steps:
            for key in ("B", "other_2"):
                row["state"]["objects"][key]["pos"][2] = 0.0
        final = steps[-1]["state"]
        for key, dz in (("B", 0.10), ("other_2", 0.05)):
            obj = final["objects"][key]
            obj["pos"][2] = obj["dz"] = dz
            score["peak_by_object_m"][obj["name"]] = dz
        score.update(lift_m=0.10, peak_lift_m=0.10, other_peak_lift_m=0.05)
        validate(steps, score, "B")
        for key in ("B", "other_2"):
            bad = deepcopy(steps)
            obj = bad[-1]["state"]["objects"][key]
            obj["pos"][2] = obj["dz"] = math.nextafter(obj["dz"], math.inf)
            self.assertRaises(ValueError, validate, bad, None, None)

    def test_reject_wrong_clock_timing_and_ownership(self):
        original, score = self.episode()
        for frame, fields in (
            (0, {"owner": 1}),
            (1, {"frame": True}),
            (2, {"seq": 3}),
            (2, {"done": True}),
            (4, {"owner": 1}),
            (8, {"done": False}),
            (12, {"requested": 3}),
            (15, {"index": 3}),
            (16, {"line": "MOVE 295 -181 146 -71 55 8"}),
        ):
            with self.subTest(frame=frame, fields=fields):
                steps = deepcopy(original)
                steps[frame].update(fields)
                self.assertRaises(ValueError, validate, steps, score, "B")
        for field, value in (
            ("sim_time", 3.14),
            ("physx_step", 843),
            ("dispatcher_time", 3.7),
            ("step", 5),
            ("reward_target", "shampoo_77"),
            ("terminal", True),
            ("success", False),
        ):
            with self.subTest(field=field):
                steps = deepcopy(original)
                steps[2]["state"][field] = value
                self.assertRaises(ValueError, validate, steps, None, None)

    def test_reconstruct_joint_references_even_if_move_is_consistently_relabelled(self):
        original, score = self.episode()
        for line in (
            "MOVE 182 -200 130 32 100 12",
            "MOVE 180 -200 130 31 100 12",
            "MOVE 180 -200 130 32 90 12",
            "MOVE 180 -200 130 32 100 10",
            "MOVE 180 -200 130 32 100 121",
            "GRASP A",
        ):
            with self.subTest(line=line):
                steps = deepcopy(original)
                for row in steps[1:4]:
                    row["line"] = line
                self.assertRaises(ValueError, validate, steps, score, "B")
        for name in ipc.JOINTS:
            with self.subTest(name=name):
                steps = deepcopy(original)
                steps[10]["state"]["action"][name][0] -= 0.001
                self.assertRaises(ValueError, validate, steps, score, "B")
        steps = deepcopy(original)
        steps[9]["state"]["action"]["bind_grasp"] = "car"
        self.assertRaises(ValueError, validate, steps, score, "B")

    def test_reject_corrupt_measurements_and_inconsistent_physical_decisions(self):
        original, score = self.episode()
        for path, value in (
            (("objects", "A", "quat", 0), 0.3),
            (("objects", "B", "pos", 0), float("nan")),
            (("objects", "B", "pos", 1), 0.20),
            (("objects", "other_2", "dz"), 0.01),
            (("objects", "A", "name"), "car_91"),
            (("distances", "A"), -0.1),
            (("eef", 2), 0.0),
            (("joints", "right_arm_joint_state", 2), 0.4),
            (("width",), 0.4),
            (("yaw",), 13.0),
        ):
            with self.subTest(path=path):
                steps = deepcopy(original)
                item = steps[6]["state"]
                for component in path[:-1]:
                    item = item[component]
                item[path[-1]] = value
                self.assertRaises(ValueError, validate, steps, score, "B")
        # Consistently falsifying dz and z must still trip the native stop rule.
        for key in ("B", "other_3"):
            steps = deepcopy(original)
            obj = steps[5]["state"]["objects"][key]
            obj["pos"][2] += 0.11
            obj["dz"] += 0.11
            self.assertRaises(ValueError, validate, steps, None, None)
        steps = deepcopy(original)
        steps[-1]["state"]["success"] = False
        self.assertRaises(ValueError, validate, steps, None, None)

    def test_recompute_entire_score_and_reject_boolean_substitution(self):
        steps, score = self.episode("A")
        for field, value in (
            ("passed", 1),
            ("native", False),
            ("lift_m", 0.4),
            ("object", "car"),
            ("peak_lift_m", 0.12),
            ("other_peak_lift_m", 0.001),
            ("reward_rebound", False),
            ("original_target", True),
            ("native_success", False),
            ("benchmark_score", True),
        ):
            with self.subTest(field=field):
                bad = dict(score)
                bad[field] = value
                self.assertRaises(ValueError, validate, steps, bad, "A")
        score["peak_by_object_m"]["other_0"] = 0.0005
        self.assertRaises(ValueError, validate, steps, score, "A")
