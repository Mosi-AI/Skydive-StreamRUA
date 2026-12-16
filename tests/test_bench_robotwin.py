"""Integration tests for the real CPU backend. Run with tools/robotwin_env.sh."""

from __future__ import annotations

import json
import math
import os
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from streamrua.bench.robotwin import create


class TestLauncher(unittest.TestCase):
    def test_unconfigured_vulkan_rejected_before_import(self):
        with (
            patch.dict(os.environ, {"VK_DRIVER_FILES": ""}),
            self.assertRaisesRegex(RuntimeError, "robotwin_env"),
        ):
            create(0, Path("."))


@unittest.skipUnless(
    os.environ.get("ROBOTWIN_HOME"), "source tools/robotwin_env.sh first"
)
class TestRoboTwin(unittest.TestCase):
    def scene(self, seed=0):
        return closing(create(seed, Path(os.environ["TMPDIR"])))

    def complete(self, env, line):
        before = env.state()
        env.start(line)
        self.assertEqual(env.state(), before)
        for tick in range(1, 101):
            done = env.tick()
            self.assertIs(type(done), bool)
            self.assertEqual(env.state()["step"], before["step"] + tick)
            if done:
                return tick
        self.fail(f"Never completed {line}")

    def verify_lift(self, env, key):
        other = "B" if key == "A" else "A"
        self.assertFalse(env.score(key)["passed"])
        self.assertEqual(self.complete(env, f"GRASP {key}"), 30)
        self.assertFalse(env.score(key)["passed"])
        with self.assertRaises(ValueError):
            env.start(f"APPROACH {other}")
        self.assertEqual(self.complete(env, f"LIFT {key}"), 22)
        before = env.state()
        score = env.score(key)
        self.assertEqual(before, env.state())
        self.assertTrue(score["passed"], score)
        self.assertFalse(env.score(other)["passed"])
        self.assertGreater(score["lift_m"], 0.1)
        self.assertGreaterEqual(score["final_bilateral_lift_ticks"], 5)
        self.assertGreater(min(score["finger_impulse_Ns"]), 1e-6)
        self.assertLess(score["other_max_displacement_m"], 0.005)
        self.assertEqual(score["other_contact_ticks"], 0)
        json.dumps([env.info, env.state(), score], allow_nan=False)

    def test_native_camera_ticks_and_interrupt(self):
        from envs.stack_blocks_two import stack_blocks_two
        from sapien.physx import PhysxCpuSystem

        from streamrua.bench.robotwin.task import LiftScene

        resets = []
        original = LiftScene.setup_demo

        def count_setup(scene, **kwargs):
            resets.append(kwargs["seed"])
            return original(scene, **kwargs)

        with patch.object(LiftScene, "setup_demo", count_setup), self.scene() as env:
            self.assertIsInstance(env.task, stack_blocks_two)
            self.assertIsInstance(env.task.scene.physx_system, PhysxCpuSystem)
            self.assertIn("llvmpipe", env.info["render_device"].lower())
            self.assertEqual(
                env.info["commands"], ["APPROACH {id}", "GRASP {id}", "LIFT {id}"]
            )
            self.assertEqual(
                env.instructions,
                {"A": "Lift the green cube.", "B": "Lift the red cube."},
            )
            self.assertEqual(env.info["layout_seed"], 91)
            first = env.state()
            self.assertEqual(first["step"], 0)
            for k in env.info["labels"]:
                self.assertAlmostEqual(
                    math.dist(first["eef"], first["waypoints"][k]),
                    first["distances"][k],
                )
            raw = env.frame()
            marked = env.image()
            self.assertEqual((raw.mode, raw.size), ("RGB", (320, 240)))
            self.assertEqual(marked.mode, "RGB")
            self.assertNotEqual(raw.tobytes(), marked.tobytes())
            self.assertEqual(env.frame().tobytes(), raw.tobytes())
            self.assertEqual(env.state(), first)
            scene = env.task.scene
            with patch.object(scene, "step", wraps=scene.step) as step:
                env.hold()
                self.assertEqual(step.call_count, 25)
                self.assertEqual(
                    first["action"]["q_target"], env.state()["action"]["q_target"]
                )
                env.start("APPROACH A")
                self.assertFalse(env.tick())
                self.assertEqual(step.call_count, 50)
            for _ in range(35):
                self.assertFalse(env.tick())
            switch = env.state()
            self.assertEqual(switch["step"], 37)
            self.assertGreater(first["distances"]["A"] - switch["distances"]["A"], 0.1)
            self.assertNotEqual(env.frame().tobytes(), raw.tobytes())
            for invalid in (
                "END",
                "APPROACH X",
                "GRASP A",
                "LIFT A",
                "APPROACH A\nGRASP A",
            ):
                with self.assertRaises(ValueError):
                    env.start(invalid)
            env.start("APPROACH B")
            self.assertEqual(switch, env.state())
            self.assertFalse(env.tick())
            after = env.state()
            self.assertEqual(after["action"]["q_start"], switch["qpos"][:7])
            self.assertLess(math.dist(switch["eef"], after["eef"]), 0.01)
            for i in range(2, 69):
                self.assertEqual(env.tick(), i == 68)
                self.assertEqual(env.state()["action"]["id"], "B")
            self.assertLess(env.state()["distances"]["B"], 0.01)
            self.verify_lift(env, "B")
            self.assertEqual(resets, [0])
            self.assertEqual(env.state()["physics_steps"], env.state()["step"] * 25)

    def test_hold_after_approach_and_resume_with_new_goal(self):
        with self.scene() as env:
            env.start("APPROACH A")
            self.assertEqual(env.state()["step"], 0)
            self.assertEqual(self.complete(env, "APPROACH B"), 68)
            stop = env.state()
            for _ in range(12):
                env.hold()
            idle = env.state()
            self.assertEqual(idle["step"], 80)
            self.assertEqual(idle["action"]["q_target"], stop["action"]["q_target"])
            self.assertLess(idle["distances"]["B"], 0.01)
            self.assertTrue(all(not any(v) for v in idle["finger_impulse_Ns"].values()))
            self.assertEqual(self.complete(env, "APPROACH A"), 68)
            self.verify_lift(env, "A")

    def test_layouts_and_label_permutations(self):
        layouts = []
        previous = {}
        for seed in range(6):
            with self.subTest(seed=seed), self.scene(seed) as env:
                self.assertEqual(env.info["layout_seed"], (91, 165, 400)[seed // 2])
                self.assertEqual(
                    env.instructions["A"],
                    "Lift the red cube." if seed % 2 else "Lift the green cube.",
                )
                objects = env.state()["objects"]
                if seed % 2:
                    self.assertEqual(objects["A"], previous["B"])
                    self.assertEqual(objects["B"], previous["A"])
                else:
                    previous = objects
                    layouts.append(tuple(objects["A"][:2]))
                if seed >= 2:
                    env.start("APPROACH A")
                    for _ in range(63):
                        self.assertFalse(env.tick())
                    self.complete(env, "APPROACH B")
                    self.verify_lift(env, "B")
        self.assertEqual(len(set(layouts)), 3)


if __name__ == "__main__":
    unittest.main()
