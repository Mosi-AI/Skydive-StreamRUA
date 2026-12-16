"""Run after sourcing tools/robodojo_env.sh. No models or Isaac processes."""

import json
import os
import unittest
from contextlib import closing
from math import dist, isclose
from pathlib import Path
from types import SimpleNamespace

from streamrua.bench.robodojo import create
from streamrua.bench.robodojo.assets import ASSETS, LAYOUT, MANIFEST, RAW, digest


class TestSource(unittest.TestCase):
    def test_manifest_describes_one_layout_and_two_x5_arms(self):
        entries = [row.split("  ", 1) for row in MANIFEST.read_text().splitlines()]
        names = {name for sha, name in entries if len(sha) == 64}
        self.assertEqual(len(names), len(entries))
        self.assertEqual(
            [p for p in names if "/Eval_Layout/" in p], ["Assets/" + LAYOUT]
        )
        self.assertEqual(sum(p.endswith("object.usdz") for p in names), 11)
        self.assertIn("Assets/Robots/x5/X5A.urdf", names)
        self.assertTrue(all(p.startswith("Assets/") and ".." not in p for p in names))


@unittest.skipUnless(
    os.environ.get("MUJOCO_GL") == "osmesa" and os.environ.get("ROBODOJO_HOME"),
    "Source tools/robodojo_env.sh for the CPU physics tests",
)
class TestPort(unittest.TestCase):
    def env(self, seed=0):
        return closing(create(seed, Path(os.environ["TMPDIR"])))

    def test_assets_and_free_objects(self):
        for row in MANIFEST.read_text().splitlines():
            sha, rel = row.split("  ", 1)
            self.assertEqual(digest(RAW / rel), sha)
        expected = json.loads((ASSETS / LAYOUT).read_text())["Rigid"]
        with self.env() as env:
            self.assertFalse(env.info["native"])
            self.assertTrue(env.info["port"])
            self.assertFalse(env.info["benchmark_score"])
            self.assertEqual(env.info["reset_count"], 1)
            self.assertEqual(env.info["labels"], ["A", "B"])
            self.assertEqual(
                env.info["commands"], ["APPROACH {id}", "GRASP {id}", "LIFT {id}"]
            )
            self.assertEqual(env.model.nu, 16)
            self.assertEqual(env.model.neq, 0)
            self.assertEqual(env.model.nmocap, 0)
            self.assertEqual(env.state()["step"], 0)
            self.assertEqual(
                {obj["name"] for obj in env.state()["objects"].values()}, set(expected)
            )
            for tag, (spec,) in expected.items():
                body = env.model.body(tag)
                self.assertAlmostEqual(body.mass[0], spec["physics"]["mass"], places=6)
                self.assertLess(dist(body.pos, spec["default_pos"]), 1e-8)
                self.assertEqual(env.model.joint(tag).type[0], 0)  # mjJNT_FREE
            json.dumps(
                [env.info, env.instructions, env.state(), env.score("A")],
                allow_nan=False,
            )

    def test_markers_only_in_model_view(self):
        with self.env() as env:
            rgb = env.frame()
            self.assertEqual(rgb.mode, "RGB")
            self.assertEqual(list(rgb.size), env.info["image_size"])
            marked = env.image()
            self.assertEqual(marked.mode, "RGB")
            self.assertNotEqual(rgb.tobytes(), marked.tobytes())
            self.assertEqual(rgb.tobytes(), env.frame().tobytes())
            self.assertEqual(env.state()["step"], 0)
            instructions = env.instructions.copy()
            env.start("APPROACH A")
            for _ in range(26):
                self.assertFalse(env.tick())
            self.assertNotEqual(env.frame().tobytes(), rgb.tobytes())
        with self.env(1) as env:
            self.assertEqual(rgb.tobytes(), env.frame().tobytes())
            self.assertNotEqual(marked.tobytes(), env.image().tobytes())
            self.assertEqual(instructions["B"], env.instructions["A"])
            self.assertEqual(instructions["A"], env.instructions["B"])

    def test_syntax_sequence_and_safe_hold(self):
        with self.env() as env:
            for line in [
                "END",
                "APPROACH C",
                "GRASP B",
                "APPROACH A\nLIFT A",
                "approach A",
            ]:
                with self.assertRaises(ValueError):
                    env.start(line)
            self.assertRaises(RuntimeError, env.tick)
            before = env.state()
            env.hold()
            self.assertEqual(env.state()["step"], 1)
            self.assertEqual(
                env.state()["action"]["joint_targets"],
                before["action"]["joint_targets"],
            )
            env.start("APPROACH A")
            self.assertFalse(env.tick())
            self.assertRaises(ValueError, env.start, "GRASP A")
            self.assertRaises(ValueError, env.start, "LIFT A")
            self.assertFalse(env.score("A")["passed"])

    def exercise(self, first, target, cut, idle):
        with self.env() as env:
            initial = env.state()
            env.start(f"APPROACH {first}")
            for i in range(1, cut + 1):
                self.assertIs(env.tick(), i == 150)
            action = env.state()["action"]["joint_targets"]
            for _ in range(idle):
                env.hold()
                self.assertEqual(env.state()["action"]["joint_targets"], action)
            previous = env.state()
            self.assertGreater(
                initial["distances"][first] - previous["distances"][first], 0.025
            )
            self.assertEqual(previous["step"], cut + idle)
            for i, (pattern, ticks) in enumerate(
                zip(env.info["commands"], [150, 56, 54])
            ):
                line = pattern.format(id=target)
                env.start(line)
                self.assertEqual(previous, env.state())
                if i == 1:
                    self.assertRaises(ValueError, env.start, f"APPROACH {first}")
                for tick in range(1, ticks + 1):
                    self.assertIs(env.tick(), tick == ticks)
                    state = env.state()
                    self.assertEqual(state["step"], previous["step"] + 1)
                    self.assertTrue(
                        isclose(state["sim_time"], state["step"] / 25, abs_tol=1e-8)
                    )
                    self.assertEqual(state["action"]["line"], line)
                    self.assertLess(dist(state["eef"], previous["eef"]), 0.008)
                    self.assertEqual(state["objects"][first]["pads"], [])
                    for key, point in state["waypoints"].items():
                        self.assertAlmostEqual(
                            state["distances"][key], dist(point, state["eef"])
                        )
                    if i == 0:
                        self.assertEqual(state["objects"][target]["pads"], [])
                    previous = state
                if i == 0:
                    self.assertLess(previous["distances"][target], 0.001)
                    self.assertRaises(ValueError, env.start, f"GRASP {first}")
                if i < 2:
                    self.assertFalse(env.score(target)["passed"])
            result = env.score(target)
            self.assertIs(result["passed"], True)
            self.assertIs(env.score(first)["passed"], False)
            self.assertGreater(result["lift_m"], 0.10)
            self.assertLess(result["other_peak_lift_m"], 0.05)
            self.assertGreaterEqual(result["bilateral_hold_ticks"], 5)
            self.assertEqual(result["contact_pads"], [7, 8])
            self.assertEqual(result["other_pad_contacts"], [])
            self.assertEqual(previous, env.state())
            for _ in range(25):
                env.hold()
            self.assertIs(env.score(target)["passed"], True)

    def test_switch_during_approach(self):
        self.exercise("A", "B", 65, 0)

    def test_switch_after_full_approach_and_wait(self):
        self.exercise("B", "A", 150, 40)

    def test_rapid_repeated_interruptions(self):
        with self.env() as env:
            for index, letter in enumerate("ABBAAB"):
                before = env.state()
                env.start(f"APPROACH {letter}")
                self.assertEqual(before, env.state())
                for _ in range(12):
                    self.assertFalse(env.tick())
                self.assertEqual(env.state()["step"], (index + 1) * 12)
                self.assertEqual(env.state()["action"]["line"], f"APPROACH {letter}")
                self.assertFalse(
                    any(obj["pads"] for obj in env.state()["objects"].values())
                )

    def test_native_action_translation_only(self):
        # Check the API boundary without Kit. No physical result from this test.
        import numpy as np

        from streamrua.bench.robodojo.native import NativeLayout

        arms = [
            SimpleNamespace(
                type="target",
                arm_name=side + "_arm",
                gripper_name=side + "_ee",
                gripper_scale=(-0.01, 0.044),
            )
            for side in ("left", "right")
        ]
        manager = SimpleNamespace(
            robot_list=arms,
            process_name=lambda key: key + "_joint_state",
            get_joint=lambda *args: [np.zeros(6)],
            get_end_effector_real_val=lambda *args: [np.array([0.044, 0.044])],
        )
        layout = SimpleNamespace(
            get_instance_name=lambda *args: "car_11_0",
            get_instance_metadata=lambda *a, **kw: {"model_name": "car"},
        )
        upstream = SimpleNamespace(
            num_envs=1,
            robot_manager=manager,
            end_flag=[False],
            scene_manager=SimpleNamespace(layout_manager=layout),
            step_lim=200,
            take_action_cnt=[0],
        )
        sent = []

        def send(action):
            sent.append(action)
            upstream.take_action_cnt[0] += 1

        upstream.take_action = send
        bridge = NativeLayout(
            SimpleNamespace(
                task="general_pickup",
                config_name="arx_x5",
                layout_set=0,
                layout_id=3,
                env=upstream,
            )
        )
        self.assertFalse(bridge.advance())
        self.assertEqual(sent[0]["left_ee_joint_state"], [1.0])
        self.assertEqual(sent[0]["right_arm_joint_state"], [0.0] * 6)
        self.assertRaises(ValueError, bridge.advance, [1.0] * 16)
        upstream.end_flag[0] = True
        self.assertRaises(RuntimeError, bridge.advance)
        self.assertEqual(len(sent), 1)


if __name__ == "__main__":
    unittest.main()
