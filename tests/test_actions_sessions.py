"""Offline numeric sessions. All commands, time, camera bytes and scores are synthetic."""

import io
import json
import math
import tempfile
import unittest
import zlib
from collections import deque
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict
from hashlib import sha256
from itertools import count
from pathlib import Path
from struct import pack
from types import SimpleNamespace
from unittest.mock import patch

from streamrua.actions import audit, base, session
from streamrua.bench.recorder import hashes, save

LIMITS = [[-300, 300], [-250, 250], [0, 350]]
LEFT = "MOVE -120 0 120 17 92 12"
RIGHT = "MOVE 120 0 120 -32 97 12"
LAST = "MOVE 120 0 44 -32 25 3"
OLD = "MOVE -120 0 39 17 11 2"


def reach(line):
    return (line[:-1], line[-1:] + "\nOBSERVE")


def finish(line):
    return (line[:5], line[5:] + "\nEND")


class ProgramTests(unittest.TestCase):
    def test_every_split_preserves_original_and_emits_only_complete_lines(self):
        text = f" \t{RIGHT}\r\n\n{LAST}\r\nEND"
        for i in range(len(text) + 1):
            with self.subTest(split=i):
                program = base.Program(LIMITS)
                prefix = list(program.feed(text[:i]))
                self.assertEqual(
                    len(prefix), sum(bool(s.strip()) for s in text[:i].split("\n")[:-1])
                )
                self.assertIsNone(program.stop)
                actions = prefix + list(program.feed(text[i:], final=True))
                self.assertEqual(program.text, text)
                self.assertEqual(program.lines, [RIGHT, LAST, "END"])
                self.assertEqual(
                    actions,
                    [
                        (RIGHT, base.Move(120, 0, 120, -32, 97, 12)),
                        (LAST, base.Move(120, 0, 44, -32, 25, 3)),
                        ("END", None),
                    ],
                )

    def test_numeric_boundaries_and_invalid_values(self):
        self.assertEqual(
            base.Move.parse("MOVE -300 +250 .125 -180 100 120", LIMITS),
            base.Move(-300, 250, 0.125, -180, 100, 120),
        )
        for bad in (
            "301 0 0 0 0 1",
            "0 -251 0 0 0 1",
            "0 0 -1 0 0 1",
            "0 0 0 181 0 1",
            "0 0 0 0 101 1",
            "0 0 0 0 0 0",
            "0 0 0 0 0 121",
            "0 0 0 0 0 1.5",
            "NaN 0 0 0 0 1",
            "1e1 0 0 0 0 1",
            "0 0 0 0 0",
            "0 0 0 0 0 1 extra",
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                base.Move.parse("MOVE " + bad, LIMITS)
        for value in (math.inf, math.nan):
            with self.assertRaises(ValueError):
                base.Move(value, 0, 0, 0, 0, 1).validate(LIMITS)
        with self.assertRaises(ValueError):
            base.Move(0, 0, 0, 0, 0, True).validate(LIMITS)

    def test_rejects_truncation_trailing_commands_and_excess_output(self):
        for raw in (
            "END",
            "GRASP A\nEND",
            LEFT,
            LEFT + "\nEND\n" + OLD,
            LEFT + "\nOBSERVE\nEND",
            (LEFT + "\n") * 25 + "END",
            " " * 2049,
        ):
            with self.subTest(raw=raw[:50]), self.assertRaises(ValueError):
                list(base.Program(LIMITS).feed(raw, final=True))

    def test_read_only_followup_does_not_invent_motion(self):
        self.assertEqual(
            list(base.Program(LIMITS).feed("OBSERVE", final=True)), [("OBSERVE", None)]
        )

    def test_tool_format_is_selected_only_for_calibrated_arm(self):
        line = "robot.goto((0.41,-0.02,0.15), yaw=31, grip=0.9)"
        plain = base.make_program({"limits": LIMITS}, first=True)
        with self.assertRaises(ValueError):
            list(plain.feed(line, final=True))
        tool = base.make_program({"arm_frame": {}}, first=True)
        self.assertEqual(list(tool.feed(line[:-1])), [])
        ((raw, call),) = list(tool.feed(")", final=True))
        self.assertEqual(
            (raw, call.xyz, call.yaw, call.grip), (line, [0.41, -0.02, 0.15], 31, 0.9)
        )
        self.assertEqual(tool.stop, "OBSERVE")

    def test_prompt_has_no_scoring_data_or_pending_or_obsolete_moves(self):
        info = {
            "hz": 20,
            "limits": LIMITS,
            "objects": "hidden pose",
            "expected": "hidden goal",
        }
        history = [
            {"text": "Move left", "started": [LEFT]},
            {"text": "改为右边", "started": [RIGHT], "pending": [LAST]},
        ]
        for first in (True, False):
            text = base.prompt(info, "fresh pixels", history, first)
            self.assertIn("改为右边", text)
            self.assertIn("fresh pixels", text)
            for forbidden in ("hidden pose", "hidden goal", LEFT, LAST):
                self.assertNotIn(forbidden, text)
            self.assertEqual(RIGHT in text, not first)
            if first:
                self.assertNotRegex(text, r"\bMOVE\s+[+\-.0-9]")


class FakeArm:
    """A linear test double. Only start(move) can set a destination."""

    def __init__(self, passed=True, terminal_at=None):
        self.instructions = {
            "A": "Choose the left item.",
            "B": "Choose the right item.",
        }
        self.info = {
            "hz": 20,
            "limits": LIMITS,
            "task": "fixture",
            "backend": "fake",
            "native": False,
        }
        self.step = 0
        self.xyz = [0.0, 0.0, 0.12]
        self.started = []
        self.passed = passed
        self.terminal_at = terminal_at

    def observe(self):
        return f"sample {self.step}"

    def start(self, move):
        self.started.append(move)
        self.origin = self.xyz
        self.age = 0

    def tick(self):
        move = self.started[-1]
        self.step += 1
        self.age += 1
        self.xyz = [
            a + (b / 1000 - a) * self.age / move.ticks
            for a, b in zip(self.origin, (move.x, move.y, move.z), strict=True)
        ]
        return self.age == move.ticks or self.step == self.terminal_at

    def state(self):
        objects = {"A": [-0.12, 0, 0], "B": [0.12, 0, 0]}
        return {
            "step": self.step,
            "eef": self.xyz,
            "objects": objects,
            "distances": {
                k: math.dist(self.xyz[:2], p[:2]) for k, p in objects.items()
            },
            "action": asdict(self.started[-1]) if self.started else None,
            "terminal": self.step == self.terminal_at,
        }

    def score(self, key):
        return {"target": key, "passed": self.passed}

    def close(self):
        pass


class FakeClient:
    """One worker event per poll. In-flight deltas can arrive after cancel."""

    def __init__(self, replies, *, provider="hf", model="fixture"):
        model_key = {
            "hf": "requested_model",
            "codex": "server_model",
            "chat": "model",
            "responses": "model",
        }[provider]
        self.meta = {"provider": provider, model_key: model}
        self.replies = iter(replies)
        self.messages = deque()
        self.cancelled = []
        self.polls = 0

    def submit(self, seq, prompt, path):
        self.messages.append((seq, "begin", {}))
        for chunk in next(self.replies):
            if isinstance(chunk, Exception):
                self.messages.append((seq, "fault", {"error": str(chunk)}))
                return
            if isinstance(chunk, dict):
                # Inject a malformed finish packet without generating a delta.
                self.messages.append((seq, "finish", chunk.copy()))
                return
            self.messages.append((seq, "delta", {"text": chunk}))
        self.messages.append((seq, "finish", {}))

    def send(self, op, *, id):
        if op != "cancel":
            raise AssertionError(op)
        self.cancelled.append(id)
        # A queued request cancelled before inference only emits finish.
        if (id, "begin", {}) in self.messages:
            self.messages = deque(
                item for item in self.messages if item[0] != id or item[1] == "finish"
            )

    def poll(self):
        self.polls += 1
        if self.polls > 500:
            raise AssertionError("Session did not terminate")
        if not self.messages:
            return []
        seq, event, data = self.messages.popleft()
        if event in ("finish", "fault"):
            data["cancelled"] = seq in self.cancelled
        return [
            dict(id=seq, event=event, at=session.now(), received=session.now(), **data)
        ]

    def close(self):
        pass


def write_rows(path, rows):
    path.write_text(
        "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def pixel_png(rgb):
    """One RGB pixel with a file digest distinct from the decoded pixel digest."""

    def chunk(tag, data):
        return pack(">I", len(data)) + tag + data + pack(">I", zlib.crc32(tag + data))

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(b"\x00" + rgb))
        + chunk(b"IEND", b"")
    )


class FakeWriter:
    """Synchronous ledger. Only camera digests are used, no video or image library."""

    def __init__(self, root):
        self.root = root
        self.events, self.steps = [], []
        self.count = 0

    def event(self, kind, **data):
        self.events.append(dict(kind=kind, logged=session.now(), **data))

    def capture(self, env, **control):
        state = env.state()
        self.pixels = bytes((env.step, 0, 1))
        self.rgb = sha256(self.pixels).hexdigest()
        self.steps.append(
            dict(
                frame=self.count,
                rgb=self.rgb,
                state=state,
                captured=session.now(),
                **control,
            )
        )
        self.count += 1
        return state

    def prepare(self, env, doc):
        folder = self.root / f"q{doc['seq']:02d}"
        folder.mkdir()
        path = folder / "input.png"
        image = pixel_png(self.pixels)
        path.write_bytes(image)
        save(
            folder / "input.json",
            dict(doc, rgb=self.rgb, image_sha256=sha256(image).hexdigest()),
        )
        return path

    def close(self):
        write_rows(self.root / "events.jsonl", self.events)
        write_rows(self.root / "steps.jsonl", self.steps)


class RecordedCase(unittest.TestCase):
    def episode(
        self,
        *replies,
        case="straight",
        passed=True,
        terminal_at=None,
        status=0,
        **options,
    ):
        folder = tempfile.TemporaryDirectory(prefix="numeric-sessions-")
        self.addCleanup(folder.cleanup)
        args = SimpleNamespace(
            out=Path(folder.name),
            scene="libero",
            case=case,
            seed=0,
            backend=None,
            provider="hf",
            model="fixture",
            device="cpu",
            policy="actions",
            review=True,
            swap_labels=False,
            action_format="move",
            rua_frame=None,
            port=None,
            first=None,
            pair=None,
            expect=None,
            unpaced=True,
            edit_seconds=0,
            max_views=4,
            trigger_mm=35,
            gap=1,
            budget=100,
            timeout=1,
        )
        vars(args).update(options)
        self.arm = FakeArm(passed, terminal_at)
        self.client = FakeClient(replies, provider=args.provider, model=args.model)
        clock = count(1_000_000_000, 1_000_000).__next__
        timer = SimpleNamespace(
            monotonic=lambda: clock() / 1e9, sleep=lambda seconds: None
        )
        output = io.StringIO()
        with (
            patch.object(session, "now", clock),
            patch.object(session, "time", timer),
            patch.object(session, "create", return_value=self.arm),
            patch.object(session, "Client", return_value=self.client),
            patch.object(session, "Writer", FakeWriter),
            patch.object(session, "snapshot"),
            redirect_stdout(output),
            redirect_stderr(output),
        ):
            result = session.run_episode(args)
        self.assertEqual(result, status, output.getvalue())
        (self.root,) = args.out.iterdir()
        self.events = audit.rows(self.root / "events.jsonl")
        self.steps = audit.rows(self.root / "steps.jsonl")
        self.summary = audit.read(self.root / "summary.json")
        if "error" not in self.summary:
            self.assertEqual(audit.verify_episode(self.root), self.summary)
            score = self.summary["physical"]
            self.assertEqual(score["target"], self.events_of("request")[-1]["expected"])
            self.assertIs(type(score["passed"]), bool)
            self.assertIs(score["passed"], passed)

    def events_of(self, kind):
        return [e for e in self.events if e["kind"] == kind]


class EpisodeTests(RecordedCase):
    def test_api_model_identity_matches_config_and_rejects_relabelling(self):
        for provider in ("chat", "responses"):
            with self.subTest(provider=provider):
                model = f"fixture-{provider}-2"
                self.episode(reach(LEFT), finish(OLD), provider=provider, model=model)
                cfg = audit.read(self.root / "config.json")
                path = self.root / "model.json"
                meta = audit.read(path)
                self.assertEqual((cfg["provider"], cfg["model"]), (provider, model))
                self.assertEqual(meta["provider"], cfg["provider"])
                self.assertEqual(meta["model"], cfg["model"])
                meta["model"] = "different-model"
                path.write_text(json.dumps(meta))
                with self.assertRaisesRegex(ValueError, "API model mismatch"):
                    audit.assess(self.root)

    def test_finish_text_cannot_inject_a_followup_move(self):
        self.episode(reach(LEFT), ({"text": OLD + "\nEND"},), status=1)
        self.assertIn("Only text deltas", self.summary["error"])
        self.assertEqual([e["line"] for e in self.events_of("start")], [LEFT])
        self.assertEqual(len(self.arm.started), 1)
        self.assertEqual((self.root / "q02/output.txt").read_bytes(), b"")
        self.assertEqual(audit.read(self.root / "q02/parsed.json"), [])

    def test_audit_rejects_followup_sourced_entirely_from_finish(self):
        self.episode(reach(LEFT), (OLD + "\nEND\n",))
        # Keep command times and parsed lines intact, but move the entire response
        # into the finish packet and make the raw file match the remaining deltas.
        _, delta, end = [e for e in self.events_of("worker") if e["id"] == 2]
        self.assertEqual((delta["event"], end["event"]), ("delta", "finish"))
        delta.update(event="finish", cancelled=False)
        self.events.remove(end)
        write_rows(self.root / "events.jsonl", self.events)
        (self.root / "q02/output.txt").write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "Only text deltas"):
            audit.assess(self.root)

    def test_live_ignores_stale_and_locked_edits_but_always_honours_stop(self):
        opts = SimpleNamespace(case="live", pair=None, expect=None)
        log = FakeWriter(None)
        controller = session.Session(FakeArm(), FakeClient([]), log, opts)
        controller.version = controller.owner = 2
        controller.incoming.put(("Older edit", "web", 1, 1))
        controller.inputs()
        controller.locked = True
        controller.incoming.put(("Too late", "web", 2, 2))
        controller.inputs()
        self.assertEqual([e["kind"] for e in log.events], ["rejected", "rejected"])
        self.assertEqual((controller.version, controller.owner), (2, 2))
        controller.incoming.put(("/stop", "web", 3, 1))
        with self.assertRaises(InterruptedError):
            controller.inputs()

    def test_only_complete_model_lines_drive_ticks(self):
        self.episode(reach(LEFT), finish(OLD))
        self.assertEqual(
            self.arm.started,
            [
                base.Move(-120, 0, 120, 17, 92, 12),
                base.Move(-120, 0, 39, 17, 11, 2),
            ],
        )
        self.assertIsNone(self.steps[0]["state"]["action"])
        self.assertEqual(
            [s["line"] for s in self.steps], [None] + [LEFT] * 12 + [OLD] * 2
        )
        (first,) = self.summary["timeline"]
        self.assertLess(first["first_delta_ms"], first["first_line_ms"])
        self.assertLess(first["first_line_ms"], first["control_ms"])
        self.assertLess(first["control_ms"], first["finish_ms"])
        self.assertTrue(self.events_of("start")[0]["stream_open"])
        review = audit.read(self.root / "q02/input.json")
        self.assertEqual((review["step"], review["observation"]), (1, "sample 1"))
        self.assertIn(LEFT, review["prompt"])
        self.assertNotIn(OLD, review["prompt"])
        self.assertGreater(first["followup_moving_ticks"], 0)

    def test_switch_discards_queued_actions_and_late_deltas(self):
        obsolete = (OLD + "\n" + LEFT + "\n", "invalid late output")
        self.episode(reach(LEFT), obsolete, reach(RIGHT), finish(LAST), case="switch")
        self.assertEqual(self.client.cancelled, [2])
        self.assertEqual(self.summary["discarded"], [[2, 0], [2, 1]])
        self.assertEqual(
            [e["line"] for e in self.events_of("start")], [LEFT, RIGHT, LAST]
        )
        self.assertEqual((self.root / "q02/output.txt").read_text(), "".join(obsolete))
        self.assertEqual(
            [r["line"] for r in audit.read(self.root / "q02/parsed.json")], [OLD, LEFT]
        )
        continued = [s for s in self.steps if s["owner"] < s["requested"]]
        self.assertTrue(continued)
        self.assertEqual({s["line"] for s in continued}, {LEFT})
        self.assertEqual(len(continued), self.summary["continued_approach_ticks"])
        change = self.summary["timeline"][1]
        self.assertTrue(change["interrupted_motion"])
        self.assertGreater(change["moving_ticks_before_commit"], 0)
        first = change["first_step"]
        origin = self.events_of("request")[1]["received"]
        self.assertEqual(change["closer_ms"], (self.steps[first]["end"] - origin) / 1e6)
        self.assertEqual(
            change["turn_ms"], (self.steps[first + 1]["end"] - origin) / 1e6
        )

    def test_rapid_edits_only_first_and_fourth_take_control(self):
        self.episode(
            reach(LEFT),
            finish(OLD),
            reach(RIGHT),
            reach(LEFT),
            reach(RIGHT),
            finish(LAST),
            case="rapid",
        )
        self.assertEqual(
            [e["expected"] for e in self.events_of("request")], list("ABAB")
        )
        self.assertEqual(self.summary["controls"], [1, 4])
        self.assertEqual(self.client.cancelled, [2, 3, 4])
        self.assertEqual([e["version"] for e in self.events_of("start")], [1, 4, 4])
        for t in self.summary["timeline"][1:3]:
            self.assertIsNone(t["first_step"])
            self.assertIsNone(t["control_ms"])
        self.assertEqual(self.summary["physical"]["target"], "B")

    def test_reverse_swaps_requests_and_independent_score(self):
        self.episode(
            reach(RIGHT), finish(LAST), reach(LEFT), finish(OLD), case="reverse"
        )
        self.assertEqual([e["expected"] for e in self.events_of("request")], ["B", "A"])
        self.assertEqual(self.summary["physical"]["target"], "A")
        self.assertEqual(self.summary["controls"], [1, 2])

    def test_recall_reissues_the_first_task_without_inserting_actions(self):
        self.episode(
            reach(LEFT),
            finish(OLD),
            reach(RIGHT),
            finish(LAST),
            reach(LEFT),
            finish(OLD),
            case="recall",
        )
        self.assertEqual(
            [e["expected"] for e in self.events_of("request")], list("ABA")
        )
        self.assertEqual(
            [e["line"] for e in self.events_of("start")], [LEFT, RIGHT, LEFT, OLD]
        )
        self.assertEqual(self.summary["controls"], [1, 2, 3])

    def test_current_fault_preserves_partial_output_without_actuation(self):
        self.episode(("MOVE -120 0 ", RuntimeError("provider stalled")), status=1)
        self.assertIn("provider stalled", self.summary["error"])
        self.assertEqual(self.arm.started, [])
        self.assertEqual(len(self.steps), 1)
        self.assertEqual(self.events[-1]["kind"], "abort")
        self.assertEqual((self.root / "q01/output.txt").read_bytes(), b"MOVE -120 0 ")
        self.assertEqual(audit.read(self.root / "q01/parsed.json"), [])
        with self.assertRaisesRegex(ValueError, "Incomplete episode"):
            audit.assess(self.root)

    def test_rejects_low_closed_or_absent_first_motion(self):
        for line in (
            OLD,
            LEFT.replace(" 92 ", " 59 "),
            LEFT.replace(" 120 ", " 79 "),
            "OBSERVE",
        ):
            with self.subTest(line=line):
                self.episode((line + "\n",), status=1)
                self.assertIn("First motion", self.summary["error"])
                self.assertEqual(self.arm.started, [])

    def test_physical_success_alone_does_not_count_as_streaming(self):
        self.episode((LEFT + "\nOBSERVE",), finish(OLD), status=1)
        self.assertTrue(self.summary["physical"]["passed"])
        self.assertFalse(self.summary["stream"])
        self.assertFalse(self.summary["passed"])

    def test_streaming_cannot_override_a_failed_physical_score(self):
        self.episode(reach(LEFT), finish(OLD), passed=False, status=1)
        self.assertTrue(self.summary["stream"])
        self.assertTrue(self.summary["matched"])
        self.assertFalse(self.summary["passed"])

    def test_moving_in_the_right_direction_but_missing_the_goal_is_not_matched(self):
        self.episode(reach(LEFT.replace("-120", "-12")), finish(OLD), status=1)
        entry = self.summary["timeline"][0]
        self.assertIsNotNone(entry["closer_ms"])
        self.assertGreater(entry["approach_error_mm"], entry["approach_limit_mm"])
        self.assertFalse(self.summary["matched"])
        self.assertFalse(self.summary["passed"])

    def test_native_terminal_inside_motion_ends_ticks_and_pending_actions(self):
        self.episode(reach(LEFT), finish(OLD), terminal_at=6)
        self.assertEqual(self.summary["steps"], 6)
        self.assertTrue(self.steps[-1]["state"]["terminal"])
        self.assertEqual([e["line"] for e in self.events_of("start")], [LEFT])
        self.assertIn(OLD, [e["line"] for e in self.events_of("line")])

    def test_observe_only_followup_waits_and_resumes_without_extra_ticks(self):
        self.episode(reach(LEFT), ("OBSERVE",), finish(OLD))
        self.assertEqual([e["step"] for e in self.events_of("dispatch")], [0, 1, 12])
        self.assertEqual([e["step"] for e in self.events_of("pause")], [12])
        self.assertEqual([e["step"] for e in self.events_of("resume")], [12])
        self.assertEqual(self.summary["steps"], 14)
        self.assertGreater(self.summary["physics_pause_ms"], 0)

    def test_failure_on_motion_budget_does_not_add_a_tick(self):
        self.episode(reach(LEFT), finish(OLD), budget=4, status=1)
        self.assertIn("Physical step budget exhausted", self.summary["error"])
        self.assertEqual(self.arm.step, 4)
        self.assertEqual(self.steps[-1]["state"]["step"], 4)

    def test_truncated_followup_does_not_create_a_fallback_action(self):
        self.episode(reach(LEFT), ("MOVE -120 0 39",), status=1)
        self.assertIn("error", self.summary)
        self.assertEqual([event["line"] for event in self.events_of("start")], [LEFT])
        self.assertEqual((self.root / "q02/output.txt").read_text(), "MOVE -120 0 39")
        self.assertEqual(audit.read(self.root / "q02/parsed.json"), [])

    def test_timeout_cannot_release_a_partial_command(self):
        self.episode(reach(LEFT), timeout=0.007, status=1)
        self.assertIn("timed out", self.summary["error"])
        self.assertEqual(self.arm.started, [])
        self.assertEqual((self.root / "q01/output.txt").read_text(), LEFT[:-1])

    def test_stale_job_cannot_be_relabelled_as_current_in_the_ledger(self):
        self.episode(
            reach(LEFT), finish(OLD), reach(RIGHT), finish(LAST), case="switch"
        )
        delayed = next(
            e for e in self.events_of("worker") if e["stale"] and e["event"] == "delta"
        )
        delayed["stale"] = False
        write_rows(self.root / "events.jsonl", self.events)
        with self.assertRaises(ValueError):
            audit.assess(self.root)

    def test_turn_requires_two_consecutive_ticks_and_improving_preference(self):
        self.episode(
            reach(LEFT), finish(OLD), reach(RIGHT), finish(LAST), case="switch"
        )
        cfg = audit.read(self.root / "config.json")
        env = audit.read(self.root / "environment.json")
        requests, jobs, *_ = audit._programs(
            self.root, cfg, env, self.events, self.steps
        )
        n = self.summary["timeline"][1]["first_step"]
        # First B gets closer twice, but the second tick favours A. Later a
        # 0.05 mm improvement also breaks the streak despite favouring B.
        ranges = [
            (0.4, 0.4),
            (0.4, 0.399),
            (0.35, 0.398),
            (0.36, 0.397),
            (0.37, 0.39695),
            (0.38, 0.394),
            (0.39, 0.392),
        ]
        for i, (a, b) in enumerate(ranges, n - 1):
            self.steps[i]["state"]["distances"] = {"A": a, "B": b}
        entry = audit._timeline(cfg, self.steps, requests, jobs)[1]
        origin = requests[2]["received"]
        self.assertEqual(entry["closer_ms"], (self.steps[n]["end"] - origin) / 1e6)
        self.assertEqual(entry["turn_ms"], (self.steps[n + 5]["end"] - origin) / 1e6)


class AuditTests(RecordedCase):
    """Start from an independently verified episode and change one piece of evidence."""

    def setUp(self):
        self.episode(reach(LEFT), finish(OLD))

    def reject_rows(self, name, rows, reason=None):
        write_rows(self.root / name, rows)
        # Deliberately bypass the digest check and exercise semantic reconstruction.
        with self.assertRaises(ValueError) as caught:
            audit.assess(self.root)
        if reason:
            self.assertIn(reason, str(caught.exception))

    def test_edited_model_delta_even_when_output_file_matches(self):
        delta = next(e for e in self.events if e.get("event") == "delta")
        delta["text"] = delta["text"].replace("-120", "-110")
        text = audit.transcripts(self.events)[1][0]
        (self.root / "q01/output.txt").write_bytes(text.encode())
        self.reject_rows("events.jsonl", self.events)

    def test_editing_raw_bytes_is_not_repaired_by_export(self):
        path = self.root / "q01/output.txt"
        edited = path.read_bytes().replace(b"\n", b"\r\n")
        path.write_bytes(edited)
        audit.export_text(self.root)
        self.assertEqual(path.read_bytes(), edited)
        with self.assertRaisesRegex(ValueError, "Transcript mismatch"):
            audit.assess(self.root)

    def test_modified_parsed_transcript(self):
        path = self.root / "q02/parsed.json"
        lines = audit.read(path)
        lines[0]["move"]["grip"] = 99
        path.write_text(json.dumps(lines))
        with self.assertRaisesRegex(ValueError, "Transcript mismatch"):
            audit.assess(self.root)

    def test_start_must_have_a_pending_model_line(self):
        start = self.events_of("start")[0]
        self.events.insert(self.events.index(start) + 1, start.copy())
        self.reject_rows("events.jsonl", self.events)

    def test_cannot_attribute_a_move_to_another_generation(self):
        self.events_of("start")[1]["seq"] = 1
        self.reject_rows("events.jsonl", self.events)

    def test_modified_servo_target_with_unchanged_model_line(self):
        self.events_of("start")[1]["target"]["z"] += 1
        self.reject_rows("events.jsonl", self.events)

    def test_false_streaming_claim(self):
        self.events_of("start")[0]["stream_open"] = False
        self.reject_rows("events.jsonl", self.events)

    def test_worker_received_after_it_was_logged(self):
        first = next(e for e in self.events if e.get("event") == "delta")
        first["received"] = first["logged"] + 1
        self.reject_rows("events.jsonl", self.events)

    def test_worker_cannot_report_before_dispatch(self):
        first = self.events_of("worker")[0]
        first["received"] = self.events_of("dispatch")[0]["started"] - 1
        self.reject_rows("events.jsonl", self.events)

    def test_dispatch_cannot_precede_request(self):
        request = self.events_of("request")[0]
        self.events_of("dispatch")[0]["started"] = request["received"] - 1
        self.reject_rows("events.jsonl", self.events, "Dispatch timestamp")

    def test_first_delta_cannot_precede_begin(self):
        begin, delta, *_ = self.events_of("worker")
        self.assertEqual((begin["event"], delta["event"]), ("begin", "delta"))
        delta["at"] = begin["at"] - 1
        delta["received"] = begin["received"] - 1
        self.reject_rows("events.jsonl", self.events, "Worker response ordering")

    def test_followup_dispatch_cannot_precede_previous_finish(self):
        end = next(e for e in self.events_of("worker") if e["event"] == "finish")
        review = self.events_of("dispatch")[1]
        review["started"] = end["received"] - 1
        self.assertGreaterEqual(review["started"], self.steps[review["step"]]["end"])
        self.reject_rows(
            "events.jsonl", self.events, "Observation without a model request"
        )

    def test_wrong_scoring_request(self):
        self.events[-1]["expected"] = "B"
        self.reject_rows("events.jsonl", self.events)

    def test_wrong_physical_target_even_with_correct_scoring_request(self):
        self.assertEqual(self.events[-1]["expected"], "A")
        self.events[-1]["score"]["target"] = "B"
        self.reject_rows("events.jsonl", self.events, "Invalid score or scoring target")

    def test_physical_passed_must_be_a_boolean(self):
        for value in (1, 0, "false", None):
            with self.subTest(value=value):
                self.events[-1]["score"]["passed"] = value
                self.reject_rows(
                    "events.jsonl", self.events, "Invalid score or scoring target"
                )

    def test_relabelled_local_model(self):
        path = self.root / "model.json"
        path.write_text(json.dumps({"provider": "hf", "requested_model": "another"}))
        with self.assertRaises(ValueError):
            audit.assess(self.root)

    def test_overlapping_tick_times(self):
        self.steps[3]["begin"] = self.steps[2]["end"] - 1
        self.reject_rows("steps.jsonl", self.steps)

    def test_false_tick_provenance_or_early_completion(self):
        for key, value in (
            ("owner", 2),
            ("seq", 2),
            ("index", 1),
            ("requested", 2),
            ("line", LAST),
            ("done", True),
        ):
            with self.subTest(field=key):
                changed = self.steps.copy()
                changed[3] = {**changed[3], key: value}
                self.reject_rows("steps.jsonl", changed)

    def test_missing_actuator_command(self):
        self.steps[3]["state"]["action"] = None
        self.reject_rows("steps.jsonl", self.steps)

    def test_prompt_cannot_include_a_precomputed_followup(self):
        path = self.root / "q02/input.json"
        doc = audit.read(path)
        doc["prompt"] += "\n" + OLD
        path.write_text(json.dumps(doc))
        with self.assertRaisesRegex(ValueError, "Prompt mismatch"):
            audit.assess(self.root)

    def test_followup_cannot_reuse_old_image_or_digest(self):
        old = self.root / "q01/input.png"
        folder = self.root / "q02"
        (folder / "input.png").write_bytes(old.read_bytes())
        doc = audit.read(folder / "input.json")
        doc.update(
            rgb=self.steps[0]["rgb"], image_sha256=sha256(old.read_bytes()).hexdigest()
        )
        (folder / "input.json").write_text(json.dumps(doc))
        with self.assertRaisesRegex(ValueError, "Camera digest"):
            audit.assess(self.root)

    def test_fake_timeline_rejected_even_after_rehash(self):
        self.summary["timeline"][0]["first_line_ms"] += 1
        (self.root / "summary.json").write_text(json.dumps(self.summary))
        with self.assertRaisesRegex(ValueError, "Evidence digest mismatch"):
            audit.verify_episode(self.root)
        (self.root / "hashes.json").unlink()
        hashes(self.root)
        with self.assertRaisesRegex(ValueError, "Derived result changed"):
            audit.verify_episode(self.root)
