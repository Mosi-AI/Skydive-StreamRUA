"""Contract tests with isolated native Python calls and no simulation actions."""

import io
import json
import math
import tempfile
import unittest
from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from streamrua.v04.libero import evidence, pose, validation


class PolicyOptions(unittest.TestCase):
    def cli(self, mode, *flags):
        from streamrua.v04.libero import __main__ as cli

        args = ["libero", mode, "--device", "0", *flags]
        home = {
            "STREAMRUA_HOME": ".",
            "STREAMRUA_NATIVE_HOME": ".",
            "STREAMRUA_RUNS": ".",
        }
        with (
            patch.dict("os.environ", home),
            patch("sys.argv", args),
            patch.object(cli, "check_harness"),
            patch.object(cli, "run", side_effect=lambda opts: opts),
        ):
            return cli.main()

    def test_mandatory_in_live_and_fixture_even_without_a_flag(self):
        for command in ("live", "run"):
            for flags in ([], ["--require-speed"]):
                args = self.cli(command, *flags)
                self.assertIs(args.require_speed, True)
                self.assertIs(args.explicit_motion, True)
                self.assertIs(args.motion_signatures, True)
                self.assertIs(args.historical_speed_hint, False)
                self.assertFalse(args.require_pose)
                self.assertFalse(args.pose_signatures)
            strict = self.cli(command, "--require-pose")
            self.assertTrue(strict.require_pose)
            self.assertTrue(strict.pose_signatures)
            with patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
                self.cli(command, "--no-require-speed")
        with patch("sys.stderr", io.StringIO()) as err, self.assertRaises(SystemExit):
            self.cli("run", "--historical-speed-hint")
        self.assertIn("recorded source archive", err.getvalue())

    def test_fp8_is_opt_in_and_limited_to_vllm_4b(self):
        from streamrua.v04.libero.kernels import precision_options

        for command in ("run", "live"):
            self.assertEqual(precision_options(self.cli(command)), {})
            args = self.cli(command, "--backend", "vllm", "--model", "4b", "--fp8")
            self.assertEqual(precision_options(args), {"tuning": {"fp8": True}})
            for flags in (
                (),
                ("--backend", "sglang"),
                ("--backend", "vllm", "--model", "9b"),
            ):
                with patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
                    self.cli(command, "--fp8", *flags)

    def test_lookup_rejects_incompatible_embeddings_attention_and_servers(self):
        self.assertEqual(self.cli("run").session_lookup, 0)
        self.assertEqual(self.cli("live", "--session-lookup", "6").session_lookup, 6)
        for flags in (
            ("--backend", "vllm"),
            ("--backend", "graph"),
            ("--model", "9b", "--host-embeddings"),
            ("--attention", "flash_attention_2"),
        ):
            with patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
                self.cli("run", "--session-lookup", "4", *flags)

    def test_temporal_gripper_review_is_optional(self):
        self.assertFalse(self.cli("run").review_motion)
        self.assertTrue(self.cli("live", "--review-motion").review_motion)
        for mode in ("--no-review", "--inspect-result"):
            with patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
                self.cli("run", "--review-motion", mode)

    def test_only_streamed_calls_can_return_early(self):
        for command in ("live", "run"):
            self.assertFalse(self.cli(command).return_on_rejection)
            self.assertTrue(
                self.cli(command, "--return-on-rejection").return_on_rejection
            )
            with patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
                self.cli(command, "--no-stream", "--return-on-rejection")

    def test_actor_prefill_is_opt_in_and_requires_the_cached_decoder(self):
        self.assertFalse(self.cli("run").session_prefix)
        self.assertTrue(self.cli("run", "--session-prefix").session_prefix)
        for flags in (
            ("--backend", "vllm"),
            ("--backend", "eager"),
            ("--attention", "flash_attention_2"),
            ("--model", "9b", "--host-embeddings"),
        ):
            with patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
                self.cli("run", "--session-prefix", *flags)


class SpeedContracts(unittest.TestCase):
    def test_validate_without_coercion_or_clipping(self):
        for value in (
            None,
            False,
            True,
            "0.1",
            0,
            -1,
            10**900,
            0.00999,
            0.25001,
            math.inf,
            -math.inf,
            math.nan,
            [],
            {"speed": 0.1},
        ):
            with self.subTest(value=type(value)):
                self.assertFalse(validation.valid_speed(value))
                event = validation.speed_record({"speed": value})
                json.dumps(event, allow_nan=False)
                self.assertFalse(validation.valid_speed(event["speed"]))
        for value in (0.01, 0.11, 0.25):
            self.assertTrue(validation.valid_speed(value))
            self.assertEqual(
                validation.speed_record({"speed": value}),
                {"speed": value, "dry_run": False},
            )

    def test_legacy_records_cannot_contain_rejections(self):
        self.assertEqual(evidence.check_speeds({}, [], [], []), {})
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            evidence.check_speeds({}, [{"kind": "validation_rejected"}], [], [])
        with self.assertRaisesRegex(ValueError, "requires speed"):
            evidence.check_speeds({"explicit_motion": True}, [], [], [])

    def test_complete_pose_rejects_bad_values_without_inserting_any_argument(self):
        xyz = (0.1, 0.2, 0.3)
        angles = {"pitch": 70, "yaw": -22.5, "roll": 15, "grip": 0.5}
        for value in (None, True, "7", float("nan"), float("inf"), 10**700):
            for angle in pose.ANGLES:
                record = pose.record("goto", [xyz], {**angles, angle: value})
                self.assertIn(angle, pose.error("goto", record))
                json.dumps(record, allow_nan=False)
            record = pose.record("goto", [(0.1, 0.2, value)], angles)
            self.assertIn("xyz", pose.error("goto", record))
        for xyz_part, by in ((xyz, xyz), (None, None), ((1, 2), None), ("H", None)):
            record = pose.record("goto", [xyz_part], {**angles, "by": by})
            self.assertIn("xyz", pose.error("goto", record))
        for value in ("hold", None, 1.2, -0.01, False, -math.inf):
            record = pose.record("goto", [xyz], {**angles, "grip": value})
            self.assertIn("grip", pose.error("goto", record))
        with self.assertRaisesRegex(ValueError, "Explicit pose"):
            evidence.check_speeds({"require_pose": True}, [], [], [])


@unittest.skipUnless(
    find_spec("rua_harness") and find_spec("numpy"), "Native LIBERO environment"
)
class NativeSpeedTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        from rua_harness.kernel.host import Kernel

        from streamrua.v04.libero.arguments import ValueTrace
        from streamrua.v04.libero.session import Session

        self.events = []
        self.cells = []
        s = self.session = Session.__new__(Session)
        s.calls = s.cells = 0
        s.version = 1
        s.running = SimpleNamespace(seq=1, version=1, superseded=False, gripper=False)
        s.pump = lambda: None
        s.voice = SimpleNamespace(listening=False)
        s.opts = SimpleNamespace(require_speed=True, observations_only=False)
        s.world = SimpleNamespace(
            sim=SimpleNamespace(tcp=lambda: np.eye(4)),
            step=0,
            owner=None,
            dispatch=Mock(return_value=None),
        )
        s.log = SimpleNamespace(
            event=lambda event: self.events.append(dict(event, ns=len(self.events)))
        )
        s.masks = s.console = None
        s.trace = ValueTrace()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        s.kernel = Kernel(
            Path(tmp.name) / "workspace",
            s.dispatch,
            proxy="rua_harness.benches.libero.proxy",
        )
        self.addCleanup(s.kernel.close)

    def cell(self, code):
        s = self.session
        s.cells += 1
        result = s.kernel.run(code)
        self.cells.append({"calls": result.calls})
        s.trace.finish(s.cells, code, result.restarted)
        return result

    def audit(self, events=None, trace=None):
        return evidence.check_speeds(
            {
                "require_speed": True,
                "explicit_motion": True,
                "require_pose": getattr(self.session.opts, "require_pose", False),
            },
            self.events if events is None else events,
            self.cells,
            [{}] if trace is None else trace,
        )

    def test_unhandled_prefix_validation_cancels_only_unused_tokens(self):
        from streamrua.v04.libero.session import Job

        s = self.session
        s.world.fault = None
        s.trace = None
        s.conv = Mock()
        s.ask = Mock()
        s.log.cell = self.cells.append
        s.opts.memory = False
        s.opts.return_on_rejection = True
        s.opts.budget = 720
        s.model = Mock()
        code = "robot.goto((0.5, 0., 0.3))"
        job = s.current = Job(1, 1, 0, 0, prefix=code)
        self.assertFalse(s.advance())
        self.assertTrue(job.error and job.ran and job.refused and job.rejection_stop)
        s.model.cancel.assert_called_once_with(1)
        self.assertEqual(self.events[-1]["kind"], "rejection_stop")
        s.world.dispatch.assert_not_called()
        self.assertEqual(self.audit()["speed_rejections"], 1)
        s.ask.assert_not_called()
        job.reply = {"message": {"content": "discarded suffix"}, "cancelled": True}
        self.assertFalse(s.advance())
        s.ask.assert_called_once_with("robot")
        s.conv.assistant.assert_not_called()
        feedback = s.conv.user.call_args.args[0]
        self.assertIn(self.cells[0]["error"], feedback)
        self.assertIn(code, feedback)
        self.assertNotIn("discarded suffix", feedback)
        self.assertEqual(len(self.cells), 1)
        self.assertEqual(s.calls, 1)

    def test_streamed_read_or_syntax_failure_does_not_trigger_motion_cancellation(self):
        from streamrua.v04.libero.session import Job

        s = self.session
        s.world.fault = None
        s.trace = None
        s.log.cell = self.cells.append
        s.opts.memory = False
        s.opts.return_on_rejection = True
        s.model = Mock()
        s.current = Job(1, 1, 0, 0, prefix="print(1/0)\nrobot.goto((0.5, 0., 0.3))")
        self.assertFalse(s.advance())
        self.assertIn("ZeroDivisionError", self.cells[0]["error"])
        s.model.cancel.assert_not_called()
        s.world.dispatch.assert_not_called()

    def test_native_kernel_rejects_bad_requests_before_dispatch(self):
        from rua_harness.benches.arm import ARM_SPEED, MIN_SPEED

        self.assertEqual((MIN_SPEED, ARM_SPEED), (0.01, 0.25))
        for expression in (
            "",
            "speed=None",
            "speed=True",
            "speed=False",
            "speed=0.001",
            "speed=0.3",
            "speed=float('inf')",
            "speed=-float('inf')",
            "speed=float('nan')",
            "speed='0.1'",
            "speed=np.bool_(True)",
            "speed=None, dry_run=True",
        ):
            result = self.cell(f"robot.goto({expression})")
            self.assertIn(f"ValueError: {validation.SPEED_ERROR}", result.error)
        caught = self.cell(
            "try:\n    robot.arc((0, 0, 0), 0)\nexcept ValueError:\n    print('caught')"
        )
        self.assertEqual(caught.output.strip(), "caught")
        self.assertIsNone(caught.error)
        self.session.world.dispatch.assert_not_called()
        self.assertIsNone(self.session.world.owner)
        self.assertEqual(self.session.world.step, 0)
        self.assertFalse(any(e["kind"] == "motion" for e in self.events))
        self.assertEqual(self.session.kernel.starts, 1)
        json.dumps(self.events, allow_nan=False)
        self.assertEqual(
            self.audit(),
            {"speed_checks": 13, "speed_rejections": 13, "speed_dry_runs": 0},
        )

    def test_audit_checks_nested_rejection_and_applied_controls(self):
        self.cell("robot.goto()")
        self.audit()
        truncated = [e for e in self.events if e["kind"] != "validation_rejected"]
        with self.assertRaisesRegex(ValueError, "rejection"):
            self.audit(truncated)
        with self.assertRaisesRegex(ValueError, "Motion"):
            self.audit(trace=[{}, {"index": 1}])
        with self.assertRaisesRegex(ValueError, "Repeated"):
            self.audit(self.events + [self.events[1]])
        self.cells[0]["calls"][0].pop("error")
        with self.assertRaisesRegex(ValueError, "rejection"):
            self.audit()

    def test_accepted_speeds_pass_unchanged_and_rejections_are_not_retried(self):
        result = self.cell(
            "try:\n    robot.goto(speed=None)\nexcept ValueError:\n"
            "    robot.goto(speed=0.01, dry_run=True)\n"
            "robot.arc((0, 0, 0), 0, speed=0.25)\nrobot.wait(1)"
        )
        self.assertIsNone(result.error)
        calls = self.session.world.dispatch.call_args_list
        self.assertEqual([c.args[0] for c in calls], ["goto", "arc", "wait"])
        self.assertEqual([c.args[2]["speed"] for c in calls[:2]], [0.01, 0.25])
        self.assertEqual(
            self.audit(),
            {"speed_checks": 3, "speed_rejections": 1, "speed_dry_runs": 1},
        )
        tampered = deepcopy(self.events)
        next(e for e in tampered if e["kind"] == "motion")["kwargs"]["speed"] = 0.22
        with self.assertRaisesRegex(ValueError, "Motion speed"):
            self.audit(tampered)

    def test_home_cannot_move_without_a_speed_even_if_options_are_mutated(self):
        self.session.opts.require_speed = False
        self.assertIn(validation.SPEED_ERROR, self.cell("robot.goto()").error)
        self.assertIn(validation.HOME_ERROR, self.cell("robot.home()").error)
        self.session.world.dispatch.assert_not_called()
        self.assertEqual(self.audit()["speed_rejections"], 2)
        with self.assertRaisesRegex(ValueError, "Motion"):
            self.audit(trace=[{}, {"index": 2}])
        self.cells[1]["calls"][0]["error"] = f"ValueError: {validation.SPEED_ERROR}"
        with self.assertRaisesRegex(ValueError, "rejection"):
            self.audit()

    def test_complete_pose_preserves_explicit_relative_motions_and_poses(self):
        self.session.opts.require_pose = True
        p = "pitch=34.5, yaw=12, roll=8, grip='open', speed=0.14"
        result = self.cell("robot.goto((0.4,0,0.3), pitch=34.5, yaw=12, speed=0.14)")
        self.assertIn("grip", result.error)
        self.assertIn("roll", result.error)
        self.assertIn("speed", self.cell("robot.goto()").error)
        self.assertIn("xyz", self.cell(f"robot.goto({p}, dry_run=True)").error)
        self.session.world.dispatch.assert_not_called()
        code = (
            f"robot.goto((0.4,0,0.3), {p}, dry_run=True)\n"
            f"robot.goto((0.4,0,0.3), {p})\n"
            f"robot.goto(by=(0.,-0.01,0.02), {p})"
        )
        self.assertIsNone(self.cell(code).error)
        calls = self.session.world.dispatch.call_args_list
        self.assertEqual(len(calls), 3)
        self.assertEqual(calls[1].args[2]["pitch"], 34.5)
        self.assertEqual(calls[2].args[2]["roll"], 8)
        self.assertEqual(calls[2].args[2]["grip"], "open")
        self.assertEqual(calls[2].args[2]["by"], (0.0, -0.01, 0.02))
        counts = self.audit()
        self.assertEqual(counts["speed_rejections"], 1)
        self.assertEqual(counts["pose_rejections"], 2)
        self.assertEqual(counts["speed_dry_runs"], 1)
        self.assertEqual(counts["pose_checks"], 6)
        for key, value in (("roll", 4), ("pitch", None), ("grip", "close")):
            tampered = deepcopy(self.events)
            next(e for e in tampered if e["kind"] == "motion")["kwargs"][key] = value
            with self.assertRaisesRegex(ValueError, "Motion pose"):
                self.audit(tampered)
        with self.assertRaisesRegex(ValueError, "Motion"):
            self.audit(trace=[{}, {"index": 1}])

    def test_default_arc_axis_never_counts_as_explicit(self):
        self.session.opts.require_pose = True
        code = "robot.arc((0,0,0.3), 30, grip=0.4, speed=0.1"
        self.assertIn("axis", self.cell(code + ")").error)
        self.assertIn("axis", self.cell(code + ", axis=(0,0,0))").error)
        self.assertIn("axis", self.cell(code + ", axis=(0,0,1))").error)
        self.assertIsNone(self.cell(code + ", axis='z')").error)
        self.assertEqual(self.session.world.dispatch.call_count, 1)
        self.assertEqual(self.audit()["pose_rejections"], 3)

    def test_complete_pose_prompt_preserves_native_geometry_without_implicit_angles(
        self,
    ):
        from streamrua.v04.libero import dialogue

        card = dialogue.instructions(require_pose=True, require_speed=True)
        self.assertIn(pose.GUIDANCE, card)
        self.assertNotIn("Angles you leave out", card)
        self.assertNotIn("Picking something up from above", card)
        self.assertIn("0.01 to 0.25", card)
        self.assertIn("robot.measure", card)
        self.assertIn("robot.find", card)
        self.assertNotIn("black bowl", card)
        self.assertNotIn("0.512", card)
        self.assertNotIn("speed=0.", card)
        self.assertNotIn("roll=,", card)
        self.assertIn(pose.FIELDS, card)
        self.assertFalse(any(c.isdigit() for c in pose.FIELD_GUIDE))
        config = {
            "require_speed": True,
            "explicit_motion": True,
            "motion_signatures": True,
            "require_pose": True,
            "pose_signatures": True,
        }
        message = {"phase": "robot", "messages": [{"role": "system", "content": card}]}
        legacy = dict(config, pose_signatures=False)
        evidence.check_guidance(
            message, card + dialogue.reminder(False) + pose.REMINDER, legacy
        )
        user = {"role": "user", "content": dialogue.reminder(True)}
        message["messages"].append(user)
        prompt = card + dialogue.reminder(True)
        evidence.check_guidance(message, prompt, config)
        with self.assertRaisesRegex(ValueError, "explicit-pose"):
            evidence.check_guidance(message, card + dialogue.reminder(False), config)
        conv = SimpleNamespace(messages=message["messages"])
        for content in ("Review", [{"type": "text", "text": "Review"}]):
            message["messages"].append({"role": "user", "content": content})
            with self.assertRaisesRegex(ValueError, "current actor"):
                evidence.check_guidance(message, prompt + "Review", config)
            dialogue.remind_pose(conv)
            dialogue.remind_pose(conv)
            evidence.check_guidance(
                message, prompt + "Review\n" + pose.FIELD_GUIDE, config
            )

    def test_native_prompt_matches_the_enabled_tool_contract(self):
        from streamrua.v04.libero import dialogue

        base = dialogue.instructions()
        strict = dialogue.instructions(require_speed=True)
        self.assertIn("the most and the default", base)
        self.assertNotIn("the most and the default", strict)
        self.assertNotIn("home()", strict)
        self.assertIn("0.01 to 0.25", strict)
        self.assertIn(validation.MOTION_GUIDANCE, strict)
        self.assertIn(validation.SPEED_GUIDANCE, strict)
        self.assertFalse(any(ch.isdigit() for ch in validation.SPEED_GUIDANCE))
        calls = [
            line.split("`", 2)[1]
            for line in strict.splitlines()
            if line.startswith(("| `robot.goto(", "| `robot.arc("))
        ]
        self.assertEqual(len(calls), 5)
        self.assertTrue(all("speed=" in call for call in calls))
        config = {
            "require_speed": True,
            "explicit_motion": True,
            "motion_signatures": True,
        }
        message = {
            "phase": "robot",
            "messages": [{"role": "system", "content": strict}],
        }
        evidence.check_guidance(message, strict + validation.SPEED_REMINDER, config)
        with self.assertRaisesRegex(ValueError, "reminder"):
            evidence.check_guidance(message, strict, config)
        old = strict.replace("goto(xyz, speed=", "goto(xyz, pitch=")
        message["messages"][0]["content"] = old
        with self.assertRaisesRegex(ValueError, "signatures"):
            evidence.check_guidance(message, old + validation.SPEED_REMINDER, config)
        with self.assertRaisesRegex(ValueError, "conflict"):
            dialogue.instructions(True, require_speed=True)

    def test_initial_task_card_does_not_advertise_the_rejected_home_tool(self):
        from streamrua.v04.libero import dialogue

        world = Mock()
        world.start_pictures.return_value = []
        world.card.return_value = (
            (
                "Instruction: 'please move the robot.home() box'\n"
                "Start pose of the hand (robot.home() returns to it): [0, 0, 0]"
            ),
            None,
        )
        conv = Mock()
        dialogue.first(world, conv)
        text = conv.user.call_args.args[0]
        self.assertIn("please move the robot.home() box", text)
        self.assertIn("Start pose of the hand: [0, 0, 0]", text)
        self.assertNotIn("returns to it", text)
        self.assertNotIn("First approach slowly", text)
        self.assertIn(validation.SPEED_REMINDER, text)


if __name__ == "__main__":
    unittest.main()
