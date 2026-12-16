"""CPU-only numerical command, camera and scoring checks for the X5 task port."""

from __future__ import annotations

import json
import math
import os
import unittest
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from streamrua.actions.base import Move, create


@unittest.skipUnless(
    os.environ.get("MUJOCO_GL") == "osmesa" and os.environ.get("ROBODOJO_HOME"),
    "Source tools/robodojo_env.sh for the MuJoCo CPU port",
)
class TestDojoPort(unittest.TestCase):
    @staticmethod
    def env(seed=0):
        return closing(create("robodojo", "mujoco", seed, Path(os.environ["TMPDIR"])))

    def test_unmarked_rgb_depth_and_logging(self):
        import numpy as np

        with self.env() as env:
            self.assertEqual(env.step, 0)
            self.assertEqual(env.info["hz"], 25)
            self.assertFalse(env.info["native"])
            self.assertTrue(env.info["task"])
            self.assertEqual(len(env.info["limits"]), 3)
            self.assertNotIn("commands", env.info)
            self.assertNotIn("labels", env.info)
            self.assertEqual(list(env.instructions), ["A", "B"])
            before = env.state()
            raw = env.frame()
            self.assertEqual(raw.mode, "RGB")
            self.assertEqual(raw.size, (640, 480))
            self.assertEqual(env.image().tobytes(), raw.tobytes())
            raw.paste("red", (0, 0, 10, 10))
            self.assertNotEqual(env.frame().tobytes(), raw.tobytes())
            text = env.observe()
            for token in (
                "TCP",
                "yaw",
                "finger",
                "mm",
                "deg",
                "Focal",
                "principal",
                "uv=",
                "topZ=",
            ):
                self.assertIn(token, text)
            for token in (
                "shampoo",
                "toy car",
                "target",
                "MOVE ",
                "APPROACH",
                "GRASP",
                "LIFT",
            ):
                self.assertNotIn(token, text)
            cloud = env._cloud()
            self.assertEqual(cloud.shape, (480, 640, 3))
            # A half-pixel registration error would put the flat table off by roughly 0.4 mm.
            self.assertGreater(np.count_nonzero(np.abs(cloud[:, :, 2]) < 0.01), 10000)
            self.assertEqual(env.state(), before)
            self.assertEqual(before["action"], env.data.ctrl.tolist())
            self.assertEqual(set(before["objects"]), {"A", "B"})
            for key, obj in before["objects"].items():
                self.assertAlmostEqual(
                    math.dist(before["eef"][:2], obj["pos"][:2]),
                    before["distances"][key],
                )
                self.assertEqual(len(obj["quat"]), 4)
                self.assertFalse(env.score(key)["passed"])
            self.assertFalse(before["terminal"])
            json.dumps(
                [env.info, env.instructions, before, env.score("A")], allow_nan=False
            )

    def test_metric_rays_and_anonymous_regions(self):
        import numpy as np

        from streamrua.actions.dojo_port import _rays, _regions

        rays = _rays(3, 3, 100, np.eye(3))
        np.testing.assert_allclose(rays[1, 1], [0, 0, -1])
        np.testing.assert_allclose(rays[0, 0], [-0.01, 0.01, -1])
        cloud = [0, 0, 500] + 500 * _rays(40, 50, 500, np.eye(3))
        cloud[5:20, 10:25, 2] = 40
        cloud[28:38, 35:45, 2] = 67
        cloud[0, 0, 2] = 50
        rows = _regions(cloud, np.zeros(2), [100, 100]).splitlines()
        self.assertEqual(len(rows), 2)
        self.assertIn("uv=(10,5)-(24,19)", rows[0])
        self.assertIn("topZ=40", rows[0])
        self.assertIn("topZ=67", rows[1])

    def test_model_move_controls_all_axes_and_duration(self):
        with self.env() as env:
            self.assertRaises(RuntimeError, env.tick)
            move = Move.parse("MOVE 216 -275 180 114 37 40", env.info["limits"])
            start = env.state()
            env.start(move)
            self.assertEqual(start, env.state())
            for i in range(1, move.ticks + 1):
                self.assertIs(env.tick(), i == move.ticks)
                state = env.state()
                self.assertEqual(state["step"], i)
                self.assertAlmostEqual(state["sim_time"], i / 25)
                self.assertEqual(state["action"], env.data.ctrl.tolist())
                self.assertEqual(state["action"][:8], start["action"][:8])
                if i == move.ticks // 2:
                    self.assertAlmostEqual(
                        state["grip_drive_pct"], (100 + move.grip) / 2
                    )
            self.assertLess(math.dist(state["eef"], [0.216, -0.275, 0.180]), 0.001)
            self.assertAlmostEqual(state["yaw"], move.yaw, delta=0.15)
            self.assertAlmostEqual(state["grip_drive_pct"], move.grip)
            self.assertEqual(state["action"][14], state["action"][15])
            self.assertRaises(RuntimeError, env.tick)
            self.assertEqual(env.step, move.ticks)

    def test_mid_move_replacement_and_unreachable_rejection(self):
        with self.env() as env:
            first = Move(270, -217, 174, 140, 100, 120)
            env.start(first)
            for _ in range(12):
                self.assertFalse(env.tick())
            at_cut = env.state()
            for changed in (
                {"x": math.nan},
                {"grip": 101},
                {"yaw": 181},
                {"ticks": 0},
                {"ticks": 121},
                {
                    "x": -200,
                    "y": 60,
                    "z": 350,
                },  # Inside rectangular bounds but out of radial reach.
            ):
                with self.assertRaises(ValueError):
                    env.start(replace(first, **changed))
            self.assertEqual(env.state(), at_cut)
            self.assertFalse(env.tick())  # Failed replacements have no side effects.
            env.start(Move(180, -287, 157, -140, 0, 48))
            for i in range(48):
                self.assertIs(env.tick(), i == 47)
            final = env.state()
            self.assertEqual(env.step, 61)
            self.assertLess(math.dist(final["eef"], [0.180, -0.287, 0.157]), 0.001)
            self.assertAlmostEqual(final["yaw"], -140, delta=0.25)
            self.assertEqual(final["action"][14:], [0.0, 0.0])
            env.start(Move(180, -287, 157, -140, 100, 1))
            self.assertTrue(env.tick())
            self.assertAlmostEqual(env.state()["grip_drive_pct"], 100)
            env.close()
            self.assertRaises(RuntimeError, env.start, first)
            self.assertRaises(RuntimeError, env.frame)

    def test_no_label_or_legacy_control_path(self):
        from streamrua.bench.robodojo.port import GeneralPickup

        blocked = AssertionError("Unexpected legacy control or observation")
        with (
            patch.object(GeneralPickup, "__init__", side_effect=blocked),
            patch.object(GeneralPickup, "start", side_effect=blocked),
            patch.object(GeneralPickup, "tick", side_effect=blocked),
            patch.object(GeneralPickup, "_grasp", side_effect=blocked),
            patch.object(GeneralPickup, "_approach", side_effect=blocked),
            patch.object(GeneralPickup, "state", side_effect=blocked),
            patch.object(GeneralPickup, "image", side_effect=blocked),
        ):
            observed = []
            for seed in (0, 1):
                with self.env(seed) as env:
                    self.assertFalse(hasattr(env, "motion"))
                    self.assertNotIn("approach_ticks", env.info)
                    instructions = env.instructions.copy()
                    expected = env.state()["objects"]
                    # Evaluation mappings need not even exist for rendering and control.
                    with (
                        patch.object(env, "labels", {}),
                        patch.object(env, "instructions", {}),
                    ):
                        raw = env.image().tobytes()
                        text = env.observe()
                        env.start(Move(182, -283, 185, 120, 71, 20))
                        commands = []
                        for _ in range(20):
                            env.tick()
                            commands.append(env.data.ctrl.tolist())
                        self.assertNotEqual(raw, env.image().tobytes())
                        self.assertNotEqual(text, env.observe())
                    observed.append((instructions, expected, raw, text, commands))
            zero, one = observed
            self.assertEqual(zero[0]["A"], one[0]["B"])
            self.assertEqual(zero[1]["A"], one[1]["B"])
            self.assertEqual(zero[2:], one[2:])

    def test_seed_two_changes_physical_layout_only_at_reset(self):
        import numpy as np

        def capture(seed):
            with self.env(seed) as env:
                if seed == 2:
                    self.assertEqual(env.info["layout_variant"], "custom_xy")
                    self.assertFalse(env.info["benchmark_score"])
                else:
                    self.assertNotIn("layout_variant", env.info)
                self.assertEqual(len(env.tags), 11)
                self.assertFalse(
                    any(
                        all(g in env._geom_names for g in contact.geom)
                        for contact in env.data.contact
                    )
                )
                poses = {
                    tag: (
                        env.model.body(tag).pos.copy(),
                        env.data.body(tag).xpos.copy(),
                        env.data.body(tag).xquat.copy(),
                    )
                    for tag in env.tags
                }
                self.assertTrue(all(env._height(tag) == 0 for tag in env.tags))
                before = env.state()
                image, text = env.image().tobytes(), env.observe()
                self.assertNotIn("shampoo", text)
                self.assertNotIn("toy car", text)
                # Identical free-space commands must not track the moved objects.
                env.start(Move(210, -296, 196, 130, 89, 12))
                actions = []
                for _ in range(12):
                    env.tick()
                    actions.append(env.state()["action"])
                return env.instructions, poses, before, image, text, actions

        plain = capture(0)
        shifted = capture(2)
        repeated = capture(2)
        self.assertEqual(plain[0], shifted[0])
        self.assertEqual(shifted[2:], repeated[2:])
        self.assertNotEqual(plain[3], shifted[3])
        self.assertNotEqual(plain[4], shifted[4])
        np.testing.assert_allclose(plain[5], shifted[5], atol=1e-12, rtol=0)
        offsets = {"shampoo": [30, 15, 0], "car": [-30, 10, 0]}
        self.assertTrue(offsets.keys() <= plain[1].keys())
        for tag, (model, pos, quat) in plain[1].items():
            moved, settled, rotation = shifted[1][tag]
            delta = offsets.get(tag, [0, 0, 0])
            np.testing.assert_allclose((moved - model) * 1000, delta, atol=1e-8, rtol=0)
            np.testing.assert_allclose((settled - pos) * 1000, delta, atol=1e-5, rtol=0)
            np.testing.assert_allclose(rotation, quat, atol=1e-7, rtol=0)

    def test_score_requires_height_two_pad_hold_and_other_object_limit(self):
        with self.env() as env:
            key = "A"
            tag = env.labels[key]
            other = env.labels["B"]
            with patch.object(env, "_height", return_value=0.101):
                env.held[tag] = 4
                self.assertFalse(env.score(key)["passed"])
                env.held[tag] = 5
                self.assertTrue(env.score(key)["passed"])
                env.peaks[other] = 0.051
                self.assertFalse(env.score(key)["passed"])
            env.peaks[other] = 0.05
            with patch.object(env, "_height", return_value=0.10):
                self.assertFalse(env.score(key)["passed"])


if __name__ == "__main__":
    unittest.main()
