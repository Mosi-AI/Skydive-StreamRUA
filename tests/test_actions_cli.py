"""Public command defaults and reproducibility, without a model or a simulator."""

import contextlib
import io
import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

from streamrua.actions.session import reproduce
from streamrua.bench.__main__ import arguments
from streamrua.bench.suite import expand


class ActionsCLI(unittest.TestCase):
    def test_each_fast_rua_alias_uses_arm_base(self):
        for name in ("4b", "9b", "27b-sft", "27b-rl", "27b-real", "35b"):
            with self.subTest(name):
                opts = arguments(["run", "libero", "--model", name])
                self.assertEqual(opts.policy, "actions")
                self.assertEqual((opts.action_format, opts.rua_frame), ("rua", "arm"))
                self.assertEqual(
                    opts.rua_prompt, "visual" if name == "9b" else "standard"
                )
                self.assertEqual(opts.out.name, "v03")
                self.assertEqual(opts.trigger_mm, 8)
        for scene in ("robotwin", "robodojo"):
            self.assertEqual(arguments(["run", scene]).action_format, "move")
        skills = arguments(["run", "libero", "--policy", "skills", "--staged"])
        self.assertEqual(skills.out.name, "v02")
        self.assertEqual(skills.trigger_mm, 25)

    def test_visual_prompt_is_a_model_default_with_an_explicit_override(self):
        for model in ("9b-sft", "org/Fast-RUA-9B-SFT", "fast-rua-9b"):
            cmd = ["run", "libero", "--model", model]
            self.assertEqual(arguments(cmd).rua_prompt, "visual")
            self.assertEqual(
                arguments(cmd + ["--rua-prompt", "standard"]).rua_prompt, "standard"
            )
            self.assertIsNone(arguments(cmd + ["--action-format", "move"]).rua_prompt)

    def test_cross_policy_flags_rejected_before_install_or_generation(self):
        for flag in (
            "--staged",
            "--swap-labels",
            "--no-review",
            "--rua-prompt=visual",
            "--rua-frame=arm",
            "--action-format=rua",
        ):
            with (
                self.subTest(flag),
                self.assertRaises(SystemExit),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                arguments(["run", "robotwin", flag])

    def test_reproduce_does_not_capture_credentials_and_preserves_argv(self):
        examples = [
            [
                "run",
                "libero",
                "--model",
                "9b",
                "--provider",
                "chat",
                "--rua-prompt",
                "visual",
            ],
            [
                "run",
                "robodojo",
                "--backend",
                "isaac",
                "--model",
                "astra",
                "--pair",
                "B",
                "A",
            ],
            [
                "live",
                "robotwin",
                "--expect",
                "A",
                "--port",
                "9781",
                "--first",
                "Pick up a cube.",
            ],
            ["demo", "libero", "--model", "4b", "--unpaced", "--device", "5"],
        ]
        with patch.dict(
            os.environ,
            STREAMRUA_API_KEY="not-for-recording",
            STREAMRUA_BASE_URL="https://not-for-recording.invalid/v1",
        ):
            for argv in examples:
                with self.subTest(argv=argv):
                    original = arguments(argv)
                    cmd = reproduce(vars(original))
                    self.assertNotIn("not-for-recording", json.dumps(cmd))
                    self.assertEqual(cmd["argv"][:2], ["./run.sh", "bench"])
                    restored = arguments(cmd["argv"][2:])
                    if original.port is not None:
                        original.port = 0
                    self.assertEqual(vars(restored), vars(original))

    def test_bundled_plans_explicitly_separate_actions_and_skills(self):
        plans = Path(__file__).resolve().parents[1] / "experiments" / "bench"
        checked = 0
        for plan in sorted(plans.glob("*.json")):
            policy = "actions" if plan.stem.startswith("actions") else "skills"
            for command in expand(json.loads(plan.read_text()), arguments):
                self.assertEqual(arguments(command).policy, policy)
                checked += 1
        self.assertGreater(checked, 20)
