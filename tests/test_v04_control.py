"""Controller boundary tests with an in-memory actuator spy, no physics claims."""

from __future__ import annotations

import json
import threading
import time
from types import SimpleNamespace
from typing import ClassVar

import pytest
from PIL import Image

from streamrua.actions.base import Program
from streamrua.bench.astra import Astra
from streamrua.bench.recorder import hashes, save
from streamrua.v04.audit import parse, verify_tree
from streamrua.v04.backends import Conversation
from streamrua.v04.metrics import overlap
from streamrua.v04.perception import View, format_prompt
from streamrua.v04.session import Session

LINE = "MOVE 10 -10 20 23 45 5"
NEW = "MOVE -3 22 41 44 1 2"
LIMITS = [[-100, 100], [-80, 80], [0, 240]]


class Actuator:
    info: ClassVar[dict] = {
        "sensor_protocol": "Read only",
        "limits": LIMITS,
        "hz": 20,
        "backend": "test",
        "task": "Unit test",
    }
    step = 0

    def __init__(self):
        self.starts = []
        self.photos = 0
        self.refuse = False

    def image(self):
        self.photos += 1
        return Image.new("RGB", (640, 480), (self.step, 5, 7))

    def observe(self):
        return f"observed {self.step}"

    def proprioception(self):
        return f"encoder {self.step}"

    def start(self, move):
        if self.refuse:
            raise ValueError("Out of range")
        self.starts.append(move)
        self.left = move.ticks

    def hold(self):
        self.step += 1

    def tick(self):
        self.step += 1
        self.left -= 1
        return self.left == 0


class Provider:
    def __init__(self):
        self.out = []
        self.requests = []
        self.cancels = []

    def submit(self, seq, prompt, image, *, resume_seq):
        self.requests.append((seq, prompt, image.result(), resume_seq))

    def send(self, op, **kwargs):
        assert op == "cancel"
        self.cancels.append(kwargs["id"])

    def emit(self, seq, event="delta", **kw):
        self.out.append(
            {"event": event, "id": seq, "received": time.monotonic_ns(), **kw}
        )

    def poll(self):
        items, self.out = self.out, []
        return iter(items)


class Evidence:
    def __init__(self, root):
        self.root = root
        self.events = []
        self.steps = []
        self.count = 1

    def event(self, kind, **kw):
        self.events.append({"kind": kind, **kw})

    def capture(self, env, **kw):
        self.count += 1
        self.steps.append(kw)
        return {"step": env.step}


@pytest.fixture
def run(tmp_path):
    opts = SimpleNamespace(
        mode="stream",
        scene="robotwin",
        context="session",
        cancel_at="final",
        reuse_frame=False,
        anchor=False,
        max_views=4,
        timeout=3,
    )
    session = Session(Actuator(), Provider(), Evidence(tmp_path), opts)
    session.speech = SimpleNamespace(listening=False, poll=lambda: None)
    session.request("first", "web", time.monotonic_ns())
    try:
        yield session
    finally:
        session.views.close()


def emit(run, seq, text, *, end=False, resume=False):
    run.model.emit(seq, text=text)
    if end:
        run.model.emit(seq, "finish", turn={"resume": resume})
    run.collect()


def test_whole_line_and_only_whole_line(run):
    emit(run, 1, LINE)
    run.advance()
    assert not run.env.starts
    emit(run, 1, "\n")
    run.advance()
    assert len(run.env.starts) == 1 and not run.current.ended
    assert run.log.steps[-1]["line"] == LINE


def test_pose6d_interrupt_keeps_every_model_angle(run):
    from streamrua.v04.pose6 import SYNTAX, PoseMove, PoseProgram

    run.env.info = dict(run.env.info, move_syntax=SYNTAX)
    run.env.program = PoseProgram
    run.request("second", "web", time.monotonic_ns())
    first = "MOVE6 10 -20 20 10 -15 20 63 20"
    next_move = "MOVE6 3 8 30 -14.75 2.5 -120 45 8"
    emit(run, 2, first)
    run.advance()
    assert not run.env.starts
    emit(run, 2, "\n" + first + "\n")
    run.advance()
    run.request("third", "web", time.monotonic_ns())
    assert "Your first new MOVE6 takes over" in run.model.requests[-1][1]
    emit(run, 2, first + "\nEND", end=True)
    emit(run, 3, next_move + "\n")
    run.advance()
    assert run.log.events[-1]["interrupted"]
    assert run.env.starts == [
        PoseMove.parse(line, LIMITS) for line in (first, next_move)
    ]
    assert run.log.steps[-1]["line"] == next_move and run.owner == 3
    assert len([e for e in run.log.events if e["kind"] == "discard"]) == 1


def test_pending_old_and_late_chunks_cannot_start(run):
    emit(run, 1, LINE + "\n" + NEW + "\n")
    run.advance()
    assert len(run.pending) == 1
    run.request("second", "web", time.monotonic_ns())
    assert not run.pending and run.model.cancels == [1]
    emit(run, 1, LINE + "\nEND", end=True, resume=True)
    run.advance()
    assert len(run.env.starts) == 1
    assert run.resumable is None and "second" not in run.model.requests[0][1]
    assert "first" in run.model.requests[1][1] and NEW not in run.model.requests[1][1]
    emit(run, 2, NEW + "\n")
    run.advance()
    assert len(run.env.starts) == 2 and run.owner == 2
    assert run.log.events[-1]["interrupted"]
    assert [e["line"] for e in run.log.events if e["kind"] == "discard"] == [NEW]


def test_serial_waits_for_finish_even_if_line_complete(run):
    run.opts.mode = "serial"
    emit(run, 1, LINE + "\n")
    run.advance()
    assert not run.env.starts
    emit(run, 1, "END", end=True)
    run.advance()
    assert len(run.env.starts) == 1


def test_invalid_parameters_do_not_drive_or_get_repaired(run):
    bad = LINE.replace("20", "twenty")
    emit(run, 1, bad + "\nEND")
    assert run.current.invalid and run.model.cancels == [1]
    run.advance()
    assert not run.env.starts
    run.dispatch()
    assert "Malformed numeric" in run.model.requests[-1][1]


def test_rejected_ik_discards_remaining_actions(run):
    run.env.refuse = True
    emit(run, 1, LINE + "\n" + NEW + "\nEND", end=True, resume=True)
    run.advance()
    assert not run.pending and not run.env.starts
    assert "Out of range" in run.error and run.current.invalid
    assert run.resumable is None and run.camera_sent is None


def test_rejected_final_line_cannot_resume_provider_or_omit_camera(run):
    emit(run, 1, LINE + "\nINVALID", end=True, resume=True)
    assert run.current.ended and run.current.invalid
    assert not run.pending and not run.env.starts
    assert run.resumable is None and run.camera_sent is None
    run.dispatch()
    _, prompt, image, parent = run.model.requests[-1]
    assert parent is None and image and "first" in prompt


def test_delayed_cancellation_can_keep_a_completed_history_but_never_start_old_moves(
    run,
):
    run.opts.context = "steer"
    run.opts.cancel_at = "final"
    run.speech.listening = True
    run.speech.speech_onset_ns = time.monotonic_ns()
    emit(run, 1, LINE + "\n")
    run.inputs()
    run.advance()
    assert not run.model.cancels and not run.env.starts
    emit(run, 1, "END", end=True, resume=True)
    run.speech.listening = False
    run.request("second", "web", time.monotonic_ns())
    assert not run.pending and not run.env.starts and not run.model.cancels
    run.views.jobs[-1].result()
    assert json.loads((run.log.root / "q002/input.json").read_text())["resume_seq"] == 1


def test_microphone_preempts_on_audible_input_not_silence(run):
    run.opts.cancel_at = "onset"
    run.opts.context = "steer"
    emit(run, 1, LINE + "\n")
    run.speech.listening = True
    run.speech.speech_onset_ns = None
    run.inputs()
    run.advance()
    assert not run.model.cancels and not run.env.starts
    run.speech.speech_onset_ns = time.monotonic_ns()
    run.inputs()
    run.inputs()
    assert run.model.cancels == [1] and run.current.invalid and not run.pending
    assert run.version == 1
    run.model.emit(1, "finish", cancelled=True)
    run.collect()
    assert run.current.ended


def test_reuse_is_explicit_and_expires(run):
    run.opts.context = "steer"
    run.opts.anchor = True
    emit(run, 1, LINE + "\nOBSERVE", end=True, resume=True)
    run.advance()
    run.request("edit", "web", time.monotonic_ns())
    run.views.jobs[-1].result()
    doc = json.loads((run.log.root / "q002/input.json").read_text())
    assert doc["anchor"] and doc["image_step"] == 0 and doc["step"] == 1
    assert doc["resume_seq"] == 1 and doc["wire_size"] == [320, 240]
    assert "Historical thumbnail" in doc["prompt"] and doc["observation"] == "encoder 1"
    assert run.env.photos == 1
    frame, step = run.views.edit(run.env, run.views.first.captured + 6_000_000_001)
    assert frame.step == step == 1 and run.env.photos == 2


@pytest.mark.parametrize("age", [6, 12])
def test_explicit_age_condition_attributes_the_image_and_expires(run, age):
    run.opts.context = "steer"
    run.opts.anchor = run.opts.reuse_frame = True
    run.opts.anchor_age = age
    emit(run, 1, LINE + "\nOBSERVE", end=True, resume=True)
    run.advance()
    run.request("edit", "web", time.monotonic_ns())
    run.views.jobs[-1].result()
    doc = json.loads((run.log.root / "q002/input.json").read_text())
    assert doc["anchor_age"] == age
    sent = next(e for e in run.log.events if e["kind"] == "dispatch" and e["seq"] == 2)
    elapsed = sent["started"] - run.views.first.captured
    assert doc["anchor_elapsed_ns"] == elapsed
    assert f"Image age at dispatch {elapsed / 1e9:.3f} s. " in doc["prompt"]
    assert doc["observation"] == "encoder 1" and doc["reuse_image_seq"] == 1
    cutoff = run.views.first.captured + age * 1_000_000_000
    assert run.views.edit(run.env, cutoff, max_age=age)[1] == 0
    assert run.views.edit(run.env, cutoff + 1, max_age=age)[1] == 1
    with pytest.raises(ValueError):
        run.views.edit(run.env, cutoff, max_age=30)


def test_age_study_is_explicit_and_requires_an_existing_visual_thread(monkeypatch):
    from streamrua.v04 import __main__ as entry

    monkeypatch.setattr(entry, "execute", vars)
    prefix = ["run", "robotwin"]
    flags = ["--context", "steer", "--anchor", "--reuse-frame"]
    assert "anchor_age" not in entry.main([*prefix, *flags])
    assert entry.main([*prefix, *flags, "--anchor-age", "12"])["anchor_age"] == 12
    for options in ([], flags[:-1], flags[2:]):
        with pytest.raises(SystemExit):
            entry.main([*prefix, *options, "--anchor-age", "12"])


def test_context_window_pins_first_but_bounds_middle():
    utterances = [{"version": i, "text": f"unique-{i}"} for i in range(1, 11)]
    prompt = format_prompt(
        hz=1,
        limits=LIMITS,
        protocol="protocol",
        conversation=utterances,
        current=View(1, 42, None, "sensor"),
        first=None,
        motion="motion",
        error="",
    )
    assert 'unique-1"' in prompt and "unique-10" in prompt
    assert "unique-5" not in prompt and "unique-6" in prompt


def test_rejects_end_without_prior_current_version_motion():
    with pytest.raises(ValueError, match="No numeric action"):
        list(Program(LIMITS).feed("END", final=True))
    assert list(Program(LIMITS, allow_observed_end=True).feed("END", final=True)) == [
        ("END", None)
    ]


def test_stale_thread_not_reused(monkeypatch):
    def init(self, **unused):
        self._thread = "initial"
        self.metadata = {}

    def stream(self, prompt, image, cancel):
        self.turn = {"status": "completed", "thread": self._thread or "fresh"}
        yield prompt

    monkeypatch.setattr(Astra, "__init__", init)
    monkeypatch.setattr(Astra, "stream", stream)
    engine = Conversation(reuse=True)
    stop = threading.Event()
    engine.prepare_request(1, None)
    assert list(engine.stream("a", None, stop)) == ["a"]
    assert engine.turn["resume"]
    engine.prepare_request(2, None)
    assert engine._thread is None
    assert list(engine.stream("b", None, stop)) == ["b"]
    assert engine._thread == "fresh"
    for seq in range(3, 8):
        engine.prepare_request(seq, seq - 1)
        list(engine.stream("c", None, stop))
    assert not engine.turn["resume"] and engine._thread is None
    with pytest.raises(RuntimeError):
        engine.prepare_request(8, 7)


def test_timing_uses_union_and_both_denominators():
    report = overlap([(10, 50), (30, 60)], [(10, 20), (55, 80), (10, 20)])
    assert report["fraction_of_inference"] == 0.3
    assert report["fraction_of_motion_ticks"] == round(15 / 35, 5)
    assert overlap([], [])["fraction_of_inference"] is None
    with pytest.raises(ValueError):
        overlap([(3, 1)], [])


@pytest.mark.parametrize("text", ['{"a":1,"a":2}', "[NaN]", "1e400", "[Infinity]"])
def test_bad_evidence_json(text):
    with pytest.raises(ValueError):
        parse(text)


@pytest.mark.parametrize("change", ["extra", "missing", "link", "tamper"])
def test_recording_is_immutable(tmp_path, change):
    path = tmp_path / "record.json"
    save(path, {"result": True})
    hashes(tmp_path)
    assert len(verify_tree(tmp_path)) == 64
    if change == "extra":
        save(tmp_path / "other.json", {})
    if change == "missing":
        path.unlink()
    if change == "link":
        (tmp_path / "link").symlink_to(path)
    if change == "tamper":
        path.write_text("{}")
    with pytest.raises(ValueError):
        verify_tree(tmp_path)


def test_camera_upload_can_be_omitted_only_once_with_a_completed_direct_parent(run):
    run.opts.context = "steer"
    run.opts.anchor = run.opts.reuse_frame = True
    emit(run, 1, LINE + "\nOBSERVE", end=True, resume=True)
    run.advance()
    run.request("edit", "web", time.monotonic_ns())
    run.views.jobs[-1].result()
    doc = json.loads((run.log.root / "q002/input.json").read_text())
    assert (
        doc["reuse_image_seq"] == doc["resume_seq"] == 1 and doc["wire_image"] is None
    )
    assert run.model.requests[-1][2] is None
    assert "Previous camera input from step 0" in doc["prompt"]
    assert (run.log.root / "q002/input.png").read_bytes() == (
        run.log.root / "q001/input.png"
    ).read_bytes()
    emit(run, 2, NEW + "\nEND", end=True, resume=True)
    run.advance()
    run.request("third", "web", time.monotonic_ns())
    run.views.jobs[-1].result()
    doc = json.loads((run.log.root / "q003/input.json").read_text())
    assert "reuse_image_seq" not in doc
    assert doc["wire_image"] == "steer.png" and run.model.requests[-1][2]


def test_gentle_and_brief_speech_conditions_are_independent():
    from streamrua.v04.stimulus import Speaker

    assert Speaker("robotwin", gentle=True).sounds == ("gentle-left", "right")
    assert Speaker("robotwin", reverse=True, brief=True, gentle=True).sounds == (
        "gentle-right",
        "wait-left",
    )


def test_explicit_box_recording_is_opt_in_single_arm_only(monkeypatch):
    from streamrua.v04 import __main__ as entry
    from streamrua.v04.stimulus import Speaker

    monkeypatch.setattr(entry, "execute", vars)
    assert "box" not in entry.main(["run", "robotwin"])
    assert entry.main(["run", "robotwin", "--gentle", "--box"])["box"]
    for opts in (
        ["run", "robotwin", "--brief"],
        ["run", "robotwin", "--dual-arm"],
        ["run", "dojo"],
        ["live", "robotwin"],
    ):
        with pytest.raises(SystemExit):
            entry.main([*opts, "--box"])
    assert Speaker("robotwin", gentle=True, box=True).sounds == (
        "gentle-left",
        "box-right",
    )
    assert Speaker("robotwin", True, box=True).sounds == ("red-right", "box-left")
    with pytest.raises(ValueError):
        Speaker("robotwin", box=True, brief=True)


def test_observation_codec_only_changes_wire_copy(run):
    flags = []

    def encode(text, *, restore):
        flags.append(restore)
        return text if restore else "exact reference to the previous rows"

    run.env.encode_observation = encode
    emit(run, 1, LINE + "\nOBSERVE", end=True, resume=True)
    run.advance()
    run.request("same thread", "web", time.monotonic_ns())
    run.views.jobs[-1].result()
    assert flags == [False]
    assert run.views.window[-1].sensors == "observed 1"
    wire = json.loads((run.log.root / "q002/input.json").read_text())
    assert wire["observation"] == "exact reference to the previous rows"
    run.request("interruption", "web", time.monotonic_ns())
    run.views.jobs[-1].result()
    assert flags == [False, True]
    prompt = json.loads((run.log.root / "q003/input.json").read_text())
    assert prompt["observation"] == "observed 1"
    assert run.views.first.sensors == "observed 0"


def test_arm_specific_prompt_preserves_default_protocol():
    common = {
        "hz": 10,
        "limits": LIMITS,
        "protocol": "calibration",
        "conversation": [],
        "current": View(1, 42, None, "proprioception"),
        "first": None,
        "motion": "idle",
        "error": "",
    }
    assert "MOVE x y z yaw grip ticks" in format_prompt(**common)
    syntax = "MOVE L x y z yaw grip ticks\nMOVE R x y z yaw grip ticks"
    prompt = format_prompt(**common, syntax=syntax)
    assert syntax in prompt and "MOVE x y z yaw grip ticks" not in prompt


def test_bimanual_position_and_joint_changes_are_separate():
    from streamrua.v04.metrics import motion_stats

    samples = [
        {
            "state": {
                "time_s": i / 10,
                "eef": [0, 0, 0],
                "right_eef": [0, 0, 0.01 * i],
                "qpos": [0.01 * i] * 7,
                "right_qpos": [0.02 * i] * 7 + [i * 0.07] * 2,
            }
        }
        for i in range(2)
    ]
    left = motion_stats("robotwin", samples)
    right = motion_stats("robotwin", samples, right=True)
    assert (left["max_speed_m_s"], left["max_arm_step_rad"]) == (0, 0.01)
    assert (right["max_speed_m_s"], right["max_arm_step_rad"]) == (0.1, 0.02)


@pytest.mark.parametrize(
    "case",
    [
        ["run", "dojo", "--dual-arm"],
        ["run", "robotwin", "--team"],
        ["live", "robotwin", "--dual-arm", "--team"],
        ["run", "dojo", "--natural"],
        ["run", "robotwin", "--natural", "--carry"],
    ],
)
def test_incompatible_scene_options_never_begin(case):
    from streamrua.v04.__main__ import main

    with pytest.raises(SystemExit):
        main(case)
