"""State-machine and command tests. No model, physics or GPU claims are made here."""

import io
import time
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock

from streamrua.bench.__main__ import arguments
from streamrua.bench.audit import integrity
from streamrua.bench.protocol import Invalid, Program, prompt
from streamrua.bench.recorder import hashes, save
from streamrua.bench.runner import Session
from streamrua.bench.suite import expand

INFO = {
    "labels": ["A", "B"],
    "commands": ["APPROACH {id}", "GRASP {id}", "LIFT {id}"],
    "hz": 25,
}
PLAN = "APPROACH A\nGRASP A\nLIFT A\nEND"


class ProgramTest(unittest.TestCase):
    def test_staged_programs_do_not_accept_each_others_actions(self):
        for second, text in (
            (False, "APPROACH A\nEND"),
            (True, "GRASP B\nLIFT B\nEND"),
        ):
            p = Program(INFO, second, staged=True)
            self.assertEqual(list(p.feed(text, final=True)), text.splitlines())
            self.assertTrue(p.complete)
            with self.assertRaises(Invalid):
                list(Program(INFO, second, staged=True).feed(PLAN, final=True))
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
            arguments(["run", "robotwin", "--policy", "skills", "--staged", "--no-review"])

    def test_every_stream_boundary(self):
        for i in range(len(PLAN) + 1):
            p = Program(INFO)
            prefix = list(p.feed(PLAN[:i]))
            self.assertEqual(len(prefix), PLAN[:i].count("\n"))
            self.assertFalse(p.complete)
            suffix = list(p.feed(PLAN[i:], final=True))
            self.assertEqual(prefix + suffix, PLAN.splitlines())
            self.assertTrue(p.complete)

    def test_split_crlf_no_unterminated_action(self):
        p = Program(INFO)
        for c in "APPROACH A\r":
            self.assertEqual(list(p.feed(c)), [])
        self.assertEqual(list(p.feed("\n\nGRASP A\r\n")), ["APPROACH A", "GRASP A"])
        self.assertEqual(list(p.feed("LIFT A\nEND", final=True)), ["LIFT A", "END"])

    def test_rejects_bad_programs(self):
        for text in (
            "",
            "A\n",
            "APPROACH X.",
            "APPROACH A",
            "APPROACH A\nEND",
            PLAN + "\nEND",
            PLAN.replace("GRASP A", "GRASP B"),
            PLAN.replace("GRASP A\n", ""),
            PLAN.replace("A\n", "a\n"),
            "GRASP A\n" + PLAN,
            "#\n" + PLAN,
            "X" * 2049,
            PLAN.replace("LIFT A", "LIFT A via B"),
        ):
            with self.subTest(text=text[:50]), self.assertRaises(Invalid):
                list(Program(INFO).feed(text, final=True))

    def test_schema_and_review(self):
        for key, bad in (
            ("labels", ["AA", "B"]),
            ("labels", ["A", "A"]),
            ("commands", ["GRASP {id}", "LIFT {id}"]),
            ("commands", ["APPROACH {id}", "X {extra}"]),
        ):
            with self.assertRaises(Invalid):
                Program({**INFO, key: bad})
        p = Program(INFO, True)
        list(p.feed("CHECK B\nEND", final=True))
        self.assertEqual(p.label, "B")
        self.assertRaises(Invalid, list, Program(INFO, True).feed(PLAN, final=True))

    def test_context_bound_and_no_evaluator_leak(self):
        history = [
            {"text": f"old {j}", "started": ["omitted", "A", "B", "C"]}
            for j in range(6)
        ]
        history.append({"text": "改为拿车", "started": ["GRASP B"]})
        env = SimpleNamespace(
            info=INFO, instructions={"B": "private evaluator lookup"}, prompt="visible"
        )
        q = prompt(env, history)
        self.assertIn("改为拿车", q)
        self.assertIn("old 3", q)
        for secret in ("old 2", "omitted", "GRASP B", "private evaluator"):
            self.assertNotIn(secret, q)
        self.assertTrue(q.endswith(PLAN.replace(" A", " X")))


class ControllerTest(unittest.TestCase):
    def setUp(self):
        self.env = Mock(
            spec=[
                "start",
                "tick",
                "hold",
                "reserve_motion",
                "info",
                "instructions",
                "prompt",
            ]
        )
        self.env.info = INFO
        self.env.prompt = "Choose by image"
        self.env.instructions = {"A": "first", "B": "second"}
        self.env.tick.return_value = False
        self.env.reserve_motion.return_value = False
        self.log = Mock(root=Path("."))
        self.model = Mock()
        self.opts = arguments(
            ["run", "robodojo", "--policy", "skills", "--case", "straight", "--no-review", "--unpaced"]
        )
        self.s = Session(self.env, self.model, self.log, self.opts)
        self.log.capture.side_effect = lambda env, **kw: {
            "step": self.s.state["step"] + 1,
            "distances": {"A": 1, "B": 1},
        }
        self.s.state = {"step": 0, "distances": {"A": 1, "B": 1}}
        self.s.request("first", "A")

    def feed(self, seq, text, final=False, cancelled=False):
        at = time.monotonic_ns()
        messages = (
            [{"event": "delta", "id": seq, "text": text, "at": at, "received": at}]
            if text
            else []
        )
        if final:
            messages.append(
                {
                    "event": "finish",
                    "id": seq,
                    "at": at,
                    "received": at,
                    "cancelled": cancelled,
                }
            )
        self.model.poll.return_value = messages
        self.s.collect()

    def test_partial_action_waits_for_newline(self):
        self.feed(1, "APPROACH A")
        self.s.next_tick()
        self.env.start.assert_not_called()
        self.feed(1, "\n")
        self.s.next_tick()
        self.env.start.assert_called_once_with("APPROACH A")
        self.assertFalse(self.s.plan.ended)
        self.assertIn("control", self.s.timing)

    def use_stages(self):
        self.opts.staged = self.opts.review = True
        self.s = Session(self.env, self.model, self.log, self.opts)
        self.s.state = {"step": 0, "distances": {"A": 1, "B": 1}}
        self.s.request("first", "A")
        self.feed(1, "APPROACH A\nEND", True)
        self.s.next_tick()
        self.assertEqual(self.s.state["step"], 1)
        self.assertIsNone(self.s.review)
        self.s.next_tick()
        self.assertEqual(self.s.review.seq, 2)
        second_prompt = self.model.submit.call_args.args[1]
        self.assertNotIn("APPROACH A", second_prompt)
        self.assertTrue(second_prompt.endswith("GRASP X\nLIFT X\nEND"))

    def test_followup_owns_grasp_and_lift_after_approach(self):
        self.use_stages()
        self.env.tick.return_value = True
        self.feed(2, "GRASP A\nLIFT A\n")
        self.s.next_tick()
        self.s.next_tick()
        self.env.start.assert_called_once_with("APPROACH A")
        self.feed(2, "END", True)
        self.s.next_tick()
        self.s.next_tick()
        self.assertFalse(self.s.next_tick())
        self.assertEqual(
            [c.args[0] for c in self.env.start.call_args_list],
            ["APPROACH A", "GRASP A", "LIFT A"],
        )
        self.assertEqual(
            [
                c.kwargs["seq"]
                for c in self.log.event.call_args_list
                if c.args[0] == "start"
            ],
            [1, 2, 2],
        )

    def test_wrong_followup_cannot_authorize_contact(self):
        self.use_stages()
        with self.assertRaises(Invalid):
            self.feed(2, "GRASP B\nLIFT B\nEND", True)
        self.env.start.assert_called_once_with("APPROACH A")

    def test_edit_while_requesting_remaining_actions(self):
        self.use_stages()
        self.s.request("second", "B")
        self.model.send.assert_called_once_with("cancel", id=2)
        self.feed(2, "GRASP A\nLIFT A\nEND", True, True)
        self.feed(3, "APPROACH B\nEND", True)
        self.s.next_tick()
        self.assertEqual(self.s.owner, 2)
        self.env.start.assert_called_with("APPROACH B")
        self.assertIsNone(self.s.review)

    def test_late_contact_ignored_while_approach_can_continue(self):
        self.feed(1, "APPROACH A\n")
        self.s.next_tick()
        self.s.request("second", "B")
        self.model.send.assert_called_once_with("cancel", id=1)
        self.feed(1, "GRASP A\nLIFT A\nEND", True, True)
        self.s.next_tick()
        self.env.start.assert_called_once_with("APPROACH A")
        self.assertEqual(self.s.owner, 1)
        self.assertEqual(self.env.tick.call_count, 2)
        self.feed(2, "APPROACH B\n")
        self.s.next_tick()
        self.assertEqual(self.s.owner, 2)
        self.env.start.assert_called_with("APPROACH B")
        self.assertFalse(self.s.done)
        self.assertFalse(self.s.plan.ended)

    def test_expected_id_never_overrides_selection(self):
        self.feed(1, "APPROACH B\n")
        self.s.next_tick()
        self.env.start.assert_called_once_with("APPROACH B")
        self.assertEqual(self.s.wanted, ["A"])

    def test_latest_only_even_when_stale_text_is_invalid(self):
        self.feed(1, "APPROACH A\n")
        self.s.next_tick()
        self.s.request("second", "B")
        self.s.request("third", "A")
        self.s.request("fourth", "B")
        for j in range(1, 4):
            self.feed(j, "unexpected old output", True, True)
        self.feed(4, "APPROACH B\n")
        self.s.next_tick()
        self.assertEqual(
            [c.args[0] for c in self.env.start.call_args_list],
            ["APPROACH A", "APPROACH B"],
        )
        self.assertEqual(self.s.owner, 4)

    def test_model_must_finish_before_contact(self):
        self.env.tick.return_value = True
        self.feed(1, PLAN + "\n")
        self.s.next_tick()
        self.s.next_tick()
        self.env.hold.assert_called_once()
        self.env.start.assert_called_once()
        self.feed(1, "", True)
        self.s.next_tick()
        self.env.start.assert_called_with("GRASP A")

    def test_rejected_review_blocks_contact(self):
        self.opts.review = True
        self.env.tick.return_value = True
        self.feed(1, PLAN, True)
        self.s.next_tick()
        self.s.next_tick()
        self.assertTrue(self.s.review.review)
        self.assertRaises(Invalid, self.feed, 2, "CHECK B\nEND", True)
        self.env.start.assert_called_once_with("APPROACH A")

    def test_budget_pause_has_no_fabricated_frames(self):
        self.env.tick.return_value = True
        self.feed(1, "APPROACH A\n")
        self.s.next_tick()
        self.s.request("second", "B")
        self.env.reserve_motion.return_value = True
        self.s.next_tick()
        self.s.next_tick()
        self.assertTrue(self.s.paused)
        self.env.hold.assert_not_called()
        self.assertEqual(self.log.capture.call_count, 1)
        self.feed(2, "APPROACH B\n")
        self.s.next_tick()
        self.assertFalse(self.s.paused)
        self.assertEqual(self.log.capture.call_count, 2)
        kinds = [call.args[0] for call in self.log.event.call_args_list]
        self.assertEqual(kinds.count("pause"), 1)
        self.assertEqual(kinds.count("resume"), 1)

    def test_end_may_equal_budget(self):
        self.opts.budget = 3
        self.env.tick.return_value = True
        self.feed(1, PLAN, True)
        self.assertEqual(
            [self.s.next_tick() for _ in range(4)], [True, True, True, False]
        )
        self.assertEqual(self.env.tick.call_count, 3)
        self.env.hold.assert_not_called()

    def test_live_conflicts_lock_and_stop(self):
        self.opts.case = "live"
        self.s.incoming.put(("old browser view", "web", 1, 0))
        self.s.input()
        self.assertEqual(self.s.version, 1)
        self.s.index = 1
        self.s.incoming.put(("too late", "web", 2, 1))
        self.s.input()
        self.assertEqual(self.s.version, 1)
        self.s.incoming.put(("/stop", "web", 3, 1))
        self.assertRaises(InterruptedError, self.s.input)

    def test_current_fault_and_truncation_abort(self):
        self.model.poll.return_value = [
            {"event": "fault", "id": 1, "error": "provider unavailable"}
        ]
        self.assertRaisesRegex(Invalid, "provider unavailable", self.s.collect)
        self.assertRaises(Invalid, self.feed, 1, "APPROACH A", True)


class CliChecks(unittest.TestCase):
    def test_native_config_and_legacy_defaults(self):
        p = arguments(["run", "robodojo", "--backend", "isaac", "--model", "astra"])
        self.assertEqual(
            (p.model, p.provider, p.budget), ("gpt-6.3-astra", "codex", 200)
        )
        self.assertEqual(arguments(["run", "robodojo"]).backend, "mujoco")
        self.assertEqual(arguments(["live", "libero", "--model", "4b"]).provider, "hf")
        with redirect_stderr(io.StringIO()):
            for args in (
                ["run", "libero", "--backend", "isaac"],
                ["live", "robodojo", "--unpaced"],
                ["run", "robotwin", "--expect", "B"],
                ["run", "robotwin", "--timeout", "nan"],
            ):
                self.assertRaises(SystemExit, arguments, args)

    def test_suite_expands_only_typed_known_options(self):
        base = {
            "scene": "robodojo",
            "policy": "skills",
            "model": "4b",
            "backend": "isaac",
            "review": False,
            "cases": ["switch", "rapid"],
            "pair": ["B", "A"],
        }
        commands = expand({"version": 1, "runs": [base]}, arguments)
        self.assertEqual([args[3] for args in commands], ["switch", "rapid"])
        self.assertIn("--no-review", commands[0])
        for bad in (
            {"model": "--port"},
            {"seed": False},
            {"pair": ["A", "A"]},
            {"exec": "x"},
            {"timeout": float("nan")},
            {"cases": ["live"]},
            {"review": 1},
        ):
            with self.subTest(bad=bad):
                self.assertRaises(
                    ValueError,
                    expand,
                    {"version": 1, "runs": [{**base, **bad}]},
                    arguments,
                )

    def test_integrity_separate_from_success(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            save(root / "config.json", {})
            save(root / "summary.json", {"passed": False, "error": "stopped"})
            hashes(root)
            self.assertEqual(integrity(root)["recorded_pass"], False)
            self.assertFalse(integrity(root)["assessed"])
            (root / "summary.json").write_text("{}")
            self.assertRaises(ValueError, integrity, root)
