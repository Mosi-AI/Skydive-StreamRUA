"""Portable controller checks. No native environment, registry or provider process."""

import json
import subprocess
import sys
import threading
import time
from collections import deque
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace as NS
from typing import ClassVar

import pytest
from PIL import Image

from streamrua.v05.evidence import Camera
from streamrua.v05.hearing import Inbox
from streamrua.v05.model import Reply, Request
from streamrua.v05.runtime import jev
from streamrua.v05.runtime.config import Limits, Timeouts
from streamrua.v05.runtime.controller import Runtime
from streamrua.v05.runtime.monitor import Monitor
from streamrua.v05.runtime.physical import (
    BodyContact,
    BodyContactGuard,
    HandReading,
    PhysicalMemory,
)
from streamrua.v05.runtime.semantic import SemanticWatch


def test_contact_guard_uses_physical_ticks_and_consistent_compression():
    guard = BodyContactGuard(speed_mm_s=4)
    hit = BodyContact("shell", (0, 0, 1), 45, 0.05)
    assert guard.update(2, [hit, hit]) is None
    with pytest.raises(ValueError, match="tick"):
        guard.update(2, [hit])
    assert guard.update(4, [hit]) is None
    assert guard.update(5, [BodyContact("arm", (0, 0, 1), 45, 1)]) is None
    assert guard.update(6, [hit]) is None
    assert guard.update(7, [BodyContact("shell", (0, 1, 0), 45, 1)]) is None
    assert guard.update(8, [hit]) is None
    assert guard.update(9, [BodyContact("shell", (0, 0, 1), 4, 10)]) is None
    assert guard.update(10, [hit]) is None
    assert guard.update(11, [BodyContact("shell", (0, 0, 1), -10, 1)]) is None
    assert guard.update(12, [hit]) is None
    assert guard.update(13, [BodyContact("shell", (0, 0, 1), 45, 0)]) is None
    assert guard.update(14, [hit]) is None
    assert guard.update(15, [hit]) is hit
    assert guard.update(16, []) is None
    assert guard.update(17, [hit]) is None
    for normal, speed, force in [
        ((0, 0, 2), 5, 1),
        ((float("nan"), 0, 1), 5, 1),
        ((0, 0, 1), float("inf"), 1),
        ((0, 0, 1), 5, -1),
    ]:
        with pytest.raises(ValueError):
            BodyContact("arm", normal, speed, force)
    with pytest.raises(ValueError):
        BodyContactGuard(speed_mm_s=0)


def test_public_api_imports_without_a_simulator_or_experiment_registry():
    subprocess.run(
        [
            sys.executable,
            "-BS",
            "-c",
            (
                "import sys\n"
                "from streamrua.v05.runtime import Runtime, Inbox, Limits, HandReading\n"
                "assert not any(name.startswith(('streamrua.v05.libero', 'streamrua.v05.dojo', "
                "'streamrua.v05.twin', 'streamrua.v05.ledger', 'mujoco', 'numpy', 'PIL')) "
                "for name in sys.modules)"
            ),
        ],
        check=True,
        cwd=Path(__file__).resolve().parents[1],
    )


@dataclass(frozen=True)
class Rotary:
    angle: int
    pressure: int


class Rig:
    """One rotary axis, direct contact feedback, no simulator API or depth patches."""

    info: ClassVar = {"hz": 20}
    instructions = "ROTATE angle pressure"
    step = 0
    angle = 0
    drive = 100
    contact = "free"
    ticks = 3

    def __init__(self):
        self.started = []
        self.stops = 0
        self.after_tick = lambda: None

    def state(self):
        raise AssertionError("No scoring channel in the live controller")

    def image(self):
        return Image.new("RGB", (15, 9), (self.angle, 3, 0))

    def observe(self):
        return "single view"

    def proprioception(self):
        return f"Measured angle {self.angle}"

    def read_hand(self):
        return HandReading(
            (self.angle, 0, 30),
            20 if self.drive < 100 else 40,
            self.drive,
            self.contact,
        )

    @staticmethod
    def parse(line):
        name, angle, pressure = line.split()
        if (
            name != "ROTATE"
            or not 0 <= int(angle) <= 255
            or not 0 <= int(pressure) <= 100
        ):
            raise ValueError("Invalid rotation")
        return Rotary(int(angle), int(pressure))

    def compatible(self, move):
        return self.drive == move.pressure

    def precondition(self, move, physical):
        if not self.compatible(move) and self.angle != move.angle:
            return "Do not change pressure while rotating"
        return ""

    def start(self, move):
        self.move = move
        self.remaining_ticks = self.ticks
        self.started.append(move)

    def interrupt(self):
        self.stops += 1

    def preview(self, move):
        return False

    def tick(self):
        self.remaining_ticks -= 1
        self.step += 1
        self.angle = self.move.angle
        self.drive = self.move.pressure
        if self.drive < 100:
            self.contact = "contact" if self.remaining_ticks else "carrying"
        elif self.contact != "free":
            self.contact = "opening" if self.remaining_ticks else "free"
        self.after_tick()
        return not self.remaining_ticks

    def hold(self):
        self.step += 1
        assert self.step < 2000, "Unbounded idle loop in offline fixture"

    def status(self):
        return self.proprioception()

    def remaining(self):
        return self.remaining_ticks / self.info["hz"]

    def duration(self, previous, move):
        return self.ticks / self.info["hz"]


def interpretation(context, intent="REPLACE", scope="ACTION"):
    def vote(options, choice):
        return {
            "decision": choice,
            "probabilities": {k: float(k == choice) for k in options},
        }

    options = jev.references(context.text)
    ref = "CURRENT" if scope == "CURRENT" else "NONE"
    left, right = ("P0", f"P{len(context.text) - 1}") if scope == "NEW" else (ref, ref)
    return {
        "intent": vote(jev.INTENTS, intent),
        "scope": vote(jev.SCOPE, scope),
        "first": vote(options, left),
        "last": vote(options, right),
    }


class Script:
    def __init__(self, path, respond):
        self.path, self.respond = path, respond
        self.calls = []
        self.queue = deque()

    def submit(self, **payload):
        q = Request(seq=len(self.calls) + 1, folder=self.path, **payload)
        self.calls.append(q)
        self.queue.append(q)
        return q

    def poll(self):
        if not self.queue:
            return
        q = self.queue.popleft()
        text = "READY" if q.kind == "prefill" else self.respond(q)
        if text is None:
            return
        q.text, q.ended = text, True
        yield Reply(q, time.monotonic_ns(), "finish", {"text": text})


class Trace:
    def __init__(self):
        self.events = []
        self.hook = lambda tag: None

    def record(self, state, **fields):
        assert set(state) == {"physical", "terminal"}

    def event(self, tag, **data):
        self.events.append(dict(event=tag, **data))
        self.hook(tag)

    def capture(self, env, **opts):
        pass

    def named(self, tag):
        return [e for e in self.events if e["event"] == tag]


def rig(root, stack, respond, *, interpret=interpretation, persistent=False, **kw):
    s = Runtime(
        root,
        "rotary",
        Rig(),
        Script(root, respond),
        Inbox(),
        Trace(),
        stack.enter_context(closing(Camera(root))),
        arbiter=stack.enter_context(closing(jev.Arbiter("active", interpret))),
        persistent=persistent,
        **kw,
    )
    s.period = 1_000_000
    return s


@pytest.fixture
def stack():
    from contextlib import ExitStack

    with ExitStack() as resources:
        yield resources


def state(q):
    return next(
        json.loads(row)
        for row in q.prompt.splitlines()
        if row.startswith('{"request":')
    )


def test_unlimited_calls_can_end_in_contact_then_resume_and_stop(tmp_path, stack):
    contexts = []

    def interpret(c):
        contexts.append(c)
        return interpretation(c, scope="NEW" if c.turn == 1 else "ACTION")

    def respond(q):
        data = state(q)
        assert "remaining" not in data and "GUARD MOVE" not in q.prompt
        if q.kind == "confirm":
            assert data["physical"]["contact"] == "carrying"
            return "KEEP"
        if q.seq < 20:
            return "OBSERVE"
        if q.version == 1:
            return "REPLACE\nGUARD ROTATE 0 20\nEND"
        assert data["physical"]["grasp"]["item"] == "片材"
        assert data["transition"] == "prior_load" and not data["target"]
        return "REPLACE\nROTATE 32 20\nEND"

    s = rig(tmp_path, stack, respond, interpret=interpret, persistent=True)

    def on_event(tag):
        if tag == "task_settled":
            if s.version == 1:
                s.mic.submit("转动一下")
            else:
                s.stop()

    s.log.hook = on_event
    s.mic.submit("片材")
    s.loop()
    assert s.requests == 23
    assert [r.kind for r in s.model.calls[-3:]] == ["confirm", "speech", "confirm"]
    assert s.env.started == [Rotary(0, 20), Rotary(32, 20)]
    assert s.hand.state.grasp == contexts[1].hand.grasp
    assert s.hand.state.grasp.action == (1, 20, 0)
    assert s.hand.state.drive == 20 and s.hand.state.last_release is None
    assert len(s.log.named("result_confirmed")) == 2
    assert s.log.named("halt")[-1]["reason"] == "operator stop"


@pytest.mark.parametrize("failure", ["stall", "plan", "budget"])
def test_no_progress_and_provider_deadlines_stop_the_owner(tmp_path, stack, failure):
    def respond(q):
        if q.kind == "speech":
            return "REPLACE\nGUARD ROTATE 0 20\nOBSERVE"
        return None if failure == "plan" else "OBSERVE"

    s = rig(
        tmp_path,
        stack,
        respond,
        interpret=lambda c: interpretation(c, scope="NEW"),
        limits=Limits(planner=3 if failure == "budget" else None),
        timeouts=Timeouts(progress=0.15, request=0.05),
    )
    s.mic.submit("密封垫")
    with pytest.raises(
        (RuntimeError, TimeoutError),
        match={
            "stall": "physical progress",
            "plan": "response timeout",
            "budget": "budget",
        }[failure],
    ):
        s.loop()
    assert s.log.named("halt") and not s.log.named("result_confirmed")
    assert s.paused and not s.driving and not s.pending
    assert s.hand.state.grasp.item == "密封垫" and s.hand.state.drive == 20


@pytest.mark.parametrize("reason", ["confirm", "recover"])
def test_live_planner_hold_waits_for_user_without_releasing_or_claiming_success(
    tmp_path, stack, reason
):
    def respond(q):
        if q.version == 1:
            if q.kind == "speech":
                return "REPLACE\nGUARD ROTATE 0 20\nEND"
            assert q.kind == reason
            return "HOLD"
        assert state(q)["physical"]["grasp"]["action"] == [1, 2, 0]
        return "KEEP" if q.kind == "confirm" else "REPLACE\nROTATE 9 20\nEND"

    s = rig(
        tmp_path,
        stack,
        respond,
        persistent=True,
        interpret=lambda c: interpretation(c, scope="NEW"),
    )

    def hook(event):
        if event == "halt" and s.version == 1:
            assert (
                s.paused
                and not s.pending
                and not s.driving
                and s.hand.state.drive == 20
            )
            assert not s.supervision.proof and not s.log.named("result_confirmed")
            s.mic.submit("铜片")
        if event == "task_settled":
            s.stop()

    def observe():
        if reason == "recover" and s.env.remaining_ticks == 1 and s.version == 1:
            s.supervision._begin("semantic")

    s.log.hook, s.env.after_tick = hook, observe
    s.mic.submit("磁环")
    s.loop()
    assert [e["version"] for e in s.log.named("result_confirmed")] == [2]
    assert s.env.started == [Rotary(0, 20), Rotary(9, 20)]
    assert s.hand.state.grasp.item == "磁环"


def test_two_views_must_match_the_stationary_hand_before_inspection(tmp_path, stack):
    s = rig(tmp_path, stack, lambda q: "KEEP")
    s.version = 1
    for step, angle in enumerate((0, 35, 35)):
        s.env.step, s.env.angle = step, angle
        s.hand.update(s.env, None, "", None, time.monotonic_ns())
        s.camera.pump(s.env)
        s.supervision.observe()
        assert s.supervision.ready() == (step == 2)


def test_history_keeps_measurements_when_command_ends_short(tmp_path, stack):
    def respond(q):
        if q.kind == "confirm":
            history = state(q)["execution_outcomes"]
            assert len(history) == 1
            assert "sent ROTATE 80 100" in history[0]
            assert "measured TCP(31.0,0.0,30.0) gap 40.0 mm grip free" in history[0]
            return "KEEP"
        return "REPLACE\nROTATE 80 100\nEND"

    s = rig(tmp_path, stack, respond)
    s.env.after_tick = lambda: setattr(s.env, "angle", 31)
    s.mic.submit("转到右边")
    s.loop()
    assert s.supervision.proof and s.hand.state.tcp_mm[0] == 31


def test_user_interrupt_wins_and_maintains_executed_history(tmp_path, stack):
    def respond(q):
        if q.kind == "confirm":
            return "KEEP"
        if q.version == 1:
            return "REPLACE\nGUARD ROTATE 0 20\nGUARD ROTATE 0 100\nEND"
        assert state(q)["physical"]["grasp"]["action"] == [1, 2, 0]
        assert "ROTATE 0 100" not in q.prompt.partition("Queued but")[0]
        return "REPLACE\nROTATE 80 20\nEND"

    def interpret(c):
        if c.turn == 2:
            assert c.hand.grasp.item == "磁环" and c.queued == ("GUARD ROTATE 0 100",)
            return interpretation(c, "HOLD")
        return interpretation(c, scope="NEW")

    s = rig(tmp_path, stack, respond, interpret=interpret)
    s.env.ticks = 12

    def pause():
        if s.env.step and s.env.remaining_ticks == 10 and s.version == 1:
            s.mic.submit("调整一下")

    def followup(event):
        if event == "interrupt" and s.version == 2:
            s.mic.submit("铜片")

    s.env.after_tick = pause
    s.log.hook = followup
    s.mic.submit("磁环")
    s.loop()
    assert s.version == 3 and s.hand.state.grasp.item == "磁环"
    assert [m.angle for m in s.env.started] == [0, 80] and s.env.stops == 1
    assert [a.version for a in s.memory.begun] == [1, 3]
    assert not s.pending and s.supervision.proof
    assert "interrupted" in s.outcomes[0] and "gap 20.0 mm" in s.outcomes[0]


@pytest.mark.parametrize("interpretation_of_edit", ["QUESTION", "REPLACE"])
def test_contact_dropout_during_speech_never_silently_resumes_old_actions(
    tmp_path, stack, interpretation_of_edit
):
    def respond(q):
        if q.kind == "confirm":
            return "KEEP"
        if q.seq == 2:
            return "REPLACE\nGUARD ROTATE 0 20\nGUARD ROTATE 0 100\nEND"
        data = state(q)
        assert q.kind == (
            "recover" if interpretation_of_edit == "QUESTION" else "speech"
        )
        assert data["physical"]["grasp"]["item"] == "磁环"
        assert data["physical"]["contact"] == "carrying"
        assert data["physical"]["drive"] == 20
        assert any("interrupted" in row for row in data["execution_outcomes"])
        if q.kind == "recover":
            assert data["incident"]["kind"] == "unknown" and len(data["exposures"]) == 2
        return "REPLACE\nROTATE 7 20\nEND"

    def interpret(c):
        return interpretation(
            c, "REPLACE" if c.turn == 1 else interpretation_of_edit, "NEW"
        )

    s = rig(tmp_path, stack, respond, interpret=interpret)
    s.env.ticks = 10
    original_hold, turn = s.env.hold, None

    def tick():
        nonlocal turn
        if s.env.remaining_ticks == 8 and not turn:
            turn = s.mic.begin()
        elif s.env.remaining_ticks == 7 and len(s.env.started) == 1:
            s.env.contact = "unknown"

    def hold():
        original_hold()
        if s.env.contact == "unknown":
            assert s.frozen and not s.driving and not s.pending
            s.env.contact = "carrying"
            s.mic.finish(
                turn, "近况" if interpretation_of_edit == "QUESTION" else "垫片"
            )

    s.env.after_tick, s.env.hold = tick, hold
    s.mic.submit("磁环")
    s.loop()
    assert s.env.started == [Rotary(0, 20), Rotary(7, 20)] and s.env.stops == 1
    assert s.hand.state.grasp.action == (1, 2, 0) and not s.hand.state.last_release
    assert s.supervision.proof and not s.supervision.deferred_fault
    assert [e["kind"] for e in s.log.named("grip_interlock")] == ["unknown"]


def test_safety_rejection_cannot_synthesize_a_recovery_move(tmp_path, stack):
    def respond(q):
        if q.kind == "speech":
            return "REPLACE\nGUARD ROTATE 90 20\nEND"
        if q.kind == "observe":
            assert "Do not change pressure" in q.prompt
            return "REPLACE\nROTATE 17 100\nEND"
        assert q.kind == "confirm"
        return "KEEP"

    s = rig(tmp_path, stack, respond)
    s.mic.submit("向上")
    s.loop()
    assert s.env.started == [Rotary(17, 100)]
    assert s.log.named("precondition") and s.supervision.proof


class Witness:
    def __init__(self, model, verdict="CONFLICT"):
        self.model = model
        self.verdict = verdict
        self.inspections = []

    def review(self, number, prompt, image, cancel):
        from io import BytesIO

        with Image.open(BytesIO(image.read_bytes())) as pair:
            # Two entire odd-width images. No cropping or paired-camera assumption.
            assert pair.size == (15, 18)
        self.inspections.append(prompt)
        verdict = "SATISFIED" if "UNSATISFIED" in prompt else self.verdict
        if "ROTATE 11 100" in prompt:
            verdict = "CONSISTENT" if verdict != "SATISFIED" else verdict
        self.scores = {verdict: 1.0}
        return verdict

    def close(self):
        pass


@pytest.mark.parametrize(
    "second,model,challenge",
    [
        ("CONSISTENT", "near", False),
        ("CONFLICT", "near", True),
        ("CONFLICT", "far", False),
    ],
)
def test_semantic_patrol_uses_distinct_sources_and_recaptures_before_motion(
    tmp_path, stack, monkeypatch, second, model, challenge
):
    # Permit multiple periodic reads even in a sub-second offline trajectory.
    monkeypatch.setattr("streamrua.v05.runtime.semantic.PERIOD_NS", 25_000_000)
    near, far = Witness(model, second), Witness("far")
    remote = stack.enter_context(closing(Monitor(tmp_path, far)))
    local = stack.enter_context(closing(Monitor(tmp_path, near, local=True)))

    def respond(q):
        if q.kind == "speech":
            return "REPLACE\nROTATE 77 100\nROTATE 88 100\nEND"
        if q.kind == "recover":
            assert challenge
            data = state(q)
            assert data["incident"]["advisory"] == "CONFLICT"
            assert (
                len(data["exposures"]) == 2 and data["exposures"][-1] == q.picture.step
            )
            samples = data["recent_observations"]
            assert [v["step"] for v in samples] == data["exposures"]
            assert all(v["sensors"] == "single view" and v["encoders"] for v in samples)
            assert "ROTATE 88 100" in q.prompt
            return "REPLACE\nROTATE 11 100\nEND"
        assert q.kind == "confirm"
        return "KEEP"

    s = rig(
        tmp_path, stack, respond, monitor=remote, watch=SemanticWatch("active", local)
    )
    s.env.ticks = 80
    s.mic.submit("转动")
    s.loop()
    assert near.inspections and far.inspections
    assert s.supervision.proof and bool(s.log.named("intervention")) == challenge
    if challenge:
        [hold] = s.log.named("anomaly_arbitration")
        assert set(hold["sources"]) == {"vision", "local_vision"}
        [recapture] = s.log.named("recapture")
        [request] = s.log.named("recovery_request")
        assert min(request["exposures"]) > recapture["step"] >= hold["step"]
        [tick] = s.log.named("correction_tick")
        assert request["seq"] == tick["seq"]
        assert [a.angle for a in s.env.started] == [77, 11]
        assert s.env.stops == 1 and s.supervision.incident is None
    else:
        assert [a.angle for a in s.env.started] == [77, 88]
        assert not s.env.stops and not s.log.named("recovery_request")


@pytest.mark.parametrize(
    "scores",
    [
        {"CONFLICT": float("nan")},
        {"CONFLICT": "1.0"},
        {"CONSISTENT": 1.0},
        [1.0],
    ],
)
def test_bad_reviewer_confidence_is_an_abstention(tmp_path, stack, scores):
    class Broken:
        model = "faulty"

        def review(self, *args):
            self.scores = scores
            return "CONFLICT"

    local = stack.enter_context(closing(Monitor(tmp_path, Broken(), local=True)))
    s = rig(
        tmp_path,
        stack,
        lambda q: "KEEP" if q.kind == "confirm" else "REPLACE\nROTATE 18 100\nEND",
        watch=SemanticWatch("active", local),
    )
    s.env.ticks = 55
    s.mic.submit("rotate")
    s.loop()
    [report] = s.log.named("semantic_observation")
    assert report["drop"] == "unavailable" and report["scores"] == {}
    assert not s.log.named("intervention") and s.supervision.proof


def test_sensor_contact_survives_renames_and_loss_is_not_release():
    memory = PhysicalMemory()
    env = NS(step=0)
    env.read_hand = lambda: HandReading((12, 5, 8), 21, 30, "carrying", "prior object")
    prior = memory.update(env, None, "", None, 0)
    assert prior.grasp.item == "prior object"
    env.step += 1
    env.read_hand = lambda: HandReading((13, 6, 8), 21, 30, "unknown")
    assert memory.update(env, None, "new object", None, 1).grasp is prior.grasp
    env.step += 1
    env.read_hand = lambda: HandReading((13, 6, 8), 1, 30, "free")
    lost = memory.update(env, None, "new object", None, 2)
    assert (
        lost.grasp is prior.grasp and lost.contact == "lost" and not lost.last_release
    )
    with pytest.raises(ValueError, match="Non-contiguous"):
        memory.update(env, None, "", None, 3)
    env.step += 1
    env.read_hand = lambda: HandReading((13, 6, 8), float("nan"), 30, "free")
    with pytest.raises(ValueError, match="Invalid"):
        memory.update(env, None, "", None, 4)
    assert memory.state is lost


@pytest.mark.parametrize("loss", ["lost", "free", "empty"])
@pytest.mark.parametrize("observed", ["", "new measurement"])
def test_lost_load_is_history_when_contact_returns_without_a_command(loss, observed):
    memory = PhysicalMemory()
    old = NS(version=1, seq=5, index=0)
    source = memory.sample(0, HandReading((2, 0, 7), 15, 20, "carrying"), old, "prior")
    missing = memory.sample(1, HandReading((2, 0, 7), 1, 20, loss), None, "new goal")
    assert not missing.last_release and not memory.loaded
    returned = memory.sample(
        2, HandReading((2, 0, 7), 16, 20, "contact", observed), None, "new goal"
    )
    assert memory.loaded and returned.grasp is not source.grasp
    assert returned.grasp.action == (0, 0, -1)
    assert returned.grasp.item == (observed or "unknown")
    assert not returned.last_release


def test_small_parallel_jaw_needs_a_resolvable_calibrated_contact_band():
    from streamrua.v05.runtime.parallel import ParallelJaw

    with pytest.raises(ValueError, match="contact band"):
        ParallelJaw(stroke_mm=35, depth=False)
    with pytest.raises(ValueError, match="calibration"):
        ParallelJaw(min_contact_mm=float("nan"))
    memory = ParallelJaw(stroke_mm=35, min_contact_mm=14, loss_gap_mm=10, depth=False)
    cmd = NS(version=2, seq=4, index=1, move=NS(grip=0))
    point = (0, 0, 100)
    memory.sample(0, point, 35, 100, None, "")
    for tick in range(1, 5):
        state = memory.sample(tick, point, 18, 0, cmd, "load")
    assert state.contact == "contact" and state.grasp.action == (2, 4, 1)
    for tick in (5, 6):
        state = memory.sample(tick, point, 9, 0, None, "")
    assert state.contact == "lost" and not state.last_release


def test_x5_converts_native_drive_without_scene_labels_or_panda_calibration():
    from streamrua.v05.dojo.showcase import Showcase
    from streamrua.v05.protocol import Action
    from streamrua.v05.runtime.parallel import ParallelJaw

    x5 = object.__new__(Showcase)
    x5._feedback = {
        "arms": {"right": [0.12, -0.20, 1.03, 1, 0, 0, 0]},
        "fingers": {"right": [0.044, 0.044]},
        "terminal": False,
    }
    x5.step = 0
    x5._drive = 1
    memory = ParallelJaw(stroke_mm=88, depth=False)
    state0 = memory.update(x5, None, "", None, 0)
    assert not x5.terminated() and state0.gap_mm == pytest.approx(88)
    line = "MOVE6 120 -200 75 0 0 0 40 10"
    cmd = Action(1, 2, 0, "GUARD " + line, x5.parse(line))
    x5._drive = (10 + 44 * 0.4) / 54
    assert x5.compatible(cmd.move)
    # 42 mm is less than 8 mm above the X5's free width at 40% drive.
    # An incorrect 80 mm calibration would label this as contact.
    for i in range(1, 9):
        x5.step = i
        gap = 0.021 if i <= 4 else 0.023
        x5._feedback["fingers"]["right"] = [gap, gap]
        p = memory.update(x5, cmd, "part", None, i)
        if i == 4:
            assert p.contact == "closing"
    assert p.contact == "contact" and p.grasp.item == "part" and p.drive == 40


def test_operator_cancels_during_inference_without_waiting_for_a_reply(tmp_path, stack):
    def stuck(q):
        assert q.kind == "speech"
        dispatched.set()

    dispatched = threading.Event()
    s = rig(tmp_path, stack, stuck)
    s.mic.submit("转动")
    thread = threading.Thread(target=lambda: (dispatched.wait(1), s.stop()))
    thread.start()
    try:
        s.loop()
    finally:
        thread.join(2)
    assert dispatched.is_set() and not thread.is_alive()
    assert s.current.cancel.is_set() and not s.env.started
    assert s.log.named("halt") and not s.log.named("settled")


@pytest.mark.parametrize("new_intent", ["QUESTION", "REPLACE"])
def test_onset_during_final_decision_never_applies_a_superseded_result(
    tmp_path, stack, new_intent
):
    def interpret(c):
        return interpretation(c, new_intent if c.turn == 2 else "REPLACE")

    def respond(q):
        if q.kind == "speech":
            return f"REPLACE\nROTATE {10 * q.version} 100\nEND"
        assert q.kind == "confirm"
        return "KEEP"

    s = rig(tmp_path, stack, respond, interpret=interpret)

    def interrupt(tag):
        if tag == "astra_final_request" and len(s.log.named(tag)) == 1:
            s.mic.submit("second turn")

    s.log.hook = interrupt
    s.mic.submit("first turn")
    s.loop()
    [decision] = s.log.named("result_confirmed")
    assert s.turn_id == 2
    assert decision["version"] == (1 if new_intent == "QUESTION" else 2)
    if new_intent == "QUESTION":
        assert len(s.model.calls) == 3 and len(s.env.started) == 1
    else:
        assert [a.angle for a in s.env.started] == [10, 20]
        assert any(e["stale"] and e["seq"] == 3 for e in s.log.named("worker"))


@pytest.mark.parametrize("gap", ["at_verdict", "after_verdict", "drift"])
def test_conversion_gap_cannot_revoke_a_stable_ruling_or_mask_drift(
    tmp_path, stack, gap
):
    def respond(q):
        if q.kind == "speech":
            return "REPLACE\nROTATE 12 100\nEND"
        assert q.kind == "confirm"
        if gap == "at_verdict":
            s.views.clear()
        return "KEEP"

    s = rig(tmp_path, stack, respond)
    s.mic.submit("转动")

    def delayed_camera(tag):
        if tag == "result_confirmed" and gap != "at_verdict":
            s.views.clear()
        if tag == "final_camera_wait" and gap == "drift":
            s.env.angle += 9

    s.log.hook = delayed_camera
    if gap == "drift":
        with pytest.raises(RuntimeError, match="physical state changed"):
            s.loop()
        assert s.log.named("halt") and not s.log.named("settled")
    else:
        s.loop()
        [wait] = s.log.named("final_camera_wait")
        [ready] = s.log.named("final_camera_ready")
        assert ready["seq"] == wait["seq"]
        assert ready["step"] > wait["step"] and len(ready["exposures"]) == 2
        assert s.log.named("settled")
    assert len(s.log.named("result_confirmed")) == 1
    assert len(s.env.started) == 1 and len(s.model.calls) == 3


def test_new_onset_owns_the_input_before_a_second_transcript_arrives(tmp_path, stack):
    s = rig(tmp_path, stack, lambda _: pytest.fail("No plan should be submitted"))
    s.mic.submit("earlier")
    s.inputs()
    s.arbiter.job.result(timeout=1)
    turn = s.mic.begin()
    s.inputs()
    s._arbitrate()
    assert s.listening == turn and s.version == 1 and s.confirmed.version == 1
    assert not s.log.named("arbitration")[-1]["applied"]
    assert s.log.named("arbitration")[-1]["plan_only"]
    s.collect()
    assert not s.model.calls and not s.pending and s.edit is None
    s.mic.finish(turn, "latest")
    s.inputs()
    s.arbiter.job.result(timeout=1)
    s._arbitrate()
    assert s.memory.utterances == ["earlier", "latest"] and not s.listening
    assert s.confirmed.version == turn


def test_buffered_pause_survives_a_question_and_preserves_contact(tmp_path, stack):
    contexts = []

    def interpret(c):
        contexts.append(c)
        return interpretation(c, ("REPLACE", "HOLD", "QUESTION")[c.turn - 1])

    s = rig(tmp_path, stack, lambda _: pytest.fail("No plan while paused"), interpret=interpret)
    s.hand.sample(0, HandReading((2, 3, 4), 15, 20, "carrying", "load"), None, "")
    first = s.hand.state
    for phrase in ("prior", "pause", "status"):
        s.mic.submit(phrase)
    s.inputs()
    for _ in range(3):
        s.arbiter.job.result(timeout=1)
        s._arbitrate()
        assert s.hand.state is first and not s.pending
    assert [x.turn for x in contexts] == [1, 2, 3]
    assert [x.conversation for x in contexts] == [(), ("prior",), ("prior", "pause")]
    assert contexts[-1].paused and s.paused and not s.listening
    assert [e["turn_id"] for e in s.log.named("final")] == [1, 2, 3]
    assert s.log.named("paused")[-1]["turn_id"] == 2
    prior = NS(version=1, line="ROTATE 17 100", move=Rotary(17, 100))
    assert not s.confirmed and not s._admitted(prior)


def test_append_keeps_previous_buffered_goal_without_premature_motion(tmp_path, stack):
    contexts = []

    def interpret(c):
        contexts.append(c)
        if c.turn == 1:
            return interpretation(c, "REPLACE", "NEW")
        return interpretation(c, "APPEND", "CURRENT")

    def respond(q):
        if q.kind == "confirm":
            return "KEEP"
        assert q.version == 2 and "first" in q.prompt and "also" in q.prompt
        return "REPLACE\nROTATE 17 100\nEND"

    s = rig(tmp_path, stack, respond, interpret=interpret)
    s.mic.submit("first")
    s.mic.submit("also")
    s.loop()
    assert contexts[-1].previous == contexts[-1].prior_goal == "first"
    assert s.memory.utterances == ["first", "also"]
    assert [a.angle for a in s.env.started] == [17]
    assert not s.log.named("arbitration")[0]["applied"]


@pytest.mark.parametrize("fault", ["invalid", "disconnected"])
def test_unresolved_live_turn_holds_until_an_independent_new_decision(
    tmp_path, stack, fault
):
    def interpret(c):
        if c.turn == 1:
            if fault == "disconnected":
                raise RuntimeError("provider disconnected")
            return None
        return interpretation(c)

    s = rig(tmp_path, stack, lambda _: "KEEP", interpret=interpret, persistent=True)

    def hook(tag):
        if tag == "intent_unresolved":
            assert s.paused and not s.env.started
            s.mic.submit("clarified")
        elif tag == "task_settled":
            s.stop()

    s.log.hook = hook
    s.mic.submit("unclear")
    s.loop()
    assert not s.env.started
    assert [q.kind for q in s.model.calls] == ["prefill", "speech", "confirm"]
    assert s.log.named("result_confirmed")[0]["version"] == 2


def test_foreign_depth_convention_never_enables_cartesian_checks(tmp_path, stack):
    class MetricCamera(Camera):
        def pump(self, env):
            super().pump(env)
            # This camera has no registered table frame or pad clearance.
            self.frame = NS(
                step=self.frame.step,
                ns=self.frame.ns,
                patches=[{"angle": env.angle, "range": 2}],
            )

    def respond(q):
        if q.kind == "speech":
            return "REPLACE\nROTATE 48 100\nEND"
        if q.kind == "recover":
            return "REPLACE\nROTATE 31 100\nEND"
        assert q.kind == "confirm" and len(state(q)["recent_observations"]) == 2
        return "KEEP"

    s = rig(tmp_path, stack, respond)
    s.camera = stack.enter_context(closing(MetricCamera(tmp_path)))
    reader = s.env.read_hand
    samples = []

    def read_once():
        samples.append(s.env.step)
        return reader()

    s.env.read_hand = read_once

    def challenge():
        if len(s.env.started) == 1 and s.env.remaining_ticks == 1:
            s.supervision._begin("semantic")

    s.env.after_tick = challenge
    s.mic.submit("rotate")
    s.loop()
    assert [move.angle for move in s.env.started] == [48, 31]
    assert samples == list(range(s.env.step + 1))
    assert not s.baseline and not any(v.surfaces for v in s.views)
    assert s.supervision.proof


def test_bounded_context_keeps_old_grasp_identity_and_absolute_version(tmp_path, stack):
    def respond(q):
        if q.kind == "confirm":
            return "KEEP"
        if q.version == 1:
            return "REPLACE\nGUARD ROTATE 0 20\nEND"
        return f"REPLACE\nROTATE {q.version} 20\nEND"

    s = rig(
        tmp_path,
        stack,
        respond,
        persistent=True,
        interpret=lambda c: interpretation(c, scope="NEW"),
    )

    def submit_next(event):
        if event != "task_settled":
            return
        if s.version == 40:
            s.stop()
        else:
            s.mic.submit(f"task{s.version + 1}")

    s.log.hook = submit_next
    s.mic.submit("first")
    s.loop()
    assert len(s.log.named("result_confirmed")) == 40
    assert len(s.log.named("execution_outcome")) == 40
    assert len(s.memory.utterances) == len(s.memory.begun) == 32
    assert len(s.targets) <= 2 and len(s.outcomes) <= 12
    assert "40. task40" in s.model.calls[-1].prompt
    assert s.hand.state.grasp.item == "first" and s.hand.state.grasp.action == (1, 2, 0)


def test_question_before_any_motion_and_after_confirmation_can_be_answered(
    tmp_path, stack
):
    from streamrua.v05.runtime import Dialogue

    read = []
    played = []
    owner = threading.get_ident()

    def reply(number, prompt, cancel):
        assert threading.get_ident() != owner
        packet = json.loads(prompt)
        if packet["facts"].get("intent") != "progress":
            return '{"speak": false}'
        read.append(packet)
        return json.dumps(
            {"speak": True, "text": f"generated {number}", "evidence": ["execution"]}
        )

    def answer(text, **evidence):
        played.append((text, evidence["version"]))
        if len(played) == 1:
            s.mic.submit("turn")
        else:
            s.stop()

    sink = NS(
        say=answer,
        can_say=lambda _: True,
        cancel=lambda: None,
        cancel_status=lambda: None,
    )
    dialogue = stack.enter_context(closing(Dialogue(lambda: reply, lambda *_: True)))

    def classify(c):
        return interpretation(c, "REPLACE" if c.turn == 2 else "QUESTION")

    def respond(q):
        return "KEEP" if q.kind == "confirm" else "REPLACE\nROTATE 9 100\nEND"

    s = rig(
        tmp_path,
        stack,
        respond,
        interpret=classify,
        persistent=True,
        dialogue=dialogue,
        speaker=sink,
    )
    s.log.hook = lambda tag: s.mic.submit("and now?") if tag == "task_settled" else None
    s.mic.submit("ready?")
    s.loop()
    assert [v for _, v in played] == [0, 1]
    assert [p["confirmed"] for p in read] == [False, True]
    assert read[0]["execution"]["started"] == []
    assert read[1]["execution"]["started"] == ["ROTATE 9 100"]
    assert read[1]["facts"]["adjudication"]["instructions"] == ["turn"]
    assert (
        read[1]["physical"]["step"] > read[1]["facts"]["adjudication"]["exposures"][-1]
    )
    assert s.env.started == [Rotary(9, 100)]


def test_completed_playbacks_release_futures_without_reusing_ids(tmp_path):
    from streamrua.v05.runtime import Speaker

    log = Trace()
    with closing(
        Speaker(tmp_path, log, NS(speak=lambda text: b"\x00\x00" * 16), "record")
    ) as out:
        for i in range(1, 33):
            out.say(str(i), turn_id=i, version=i, step=i, kind="speech")
            out.jobs[-1].result(timeout=2)
            assert len(out.jobs) == 1 and out.last_playback["samples"] == 16
    for tag in ("caption", "playback"):
        assert [e["reply_id"] for e in log.named(tag)] == list(range(1, 33))
    assert len(list((tmp_path / "answers").glob("*.wav"))) == 32


@pytest.mark.parametrize("fault", ["can_say", "say"])
def test_failed_audio_sink_never_steers_the_robot_or_claims_playback(
    tmp_path, stack, fault
):
    from streamrua.v05.runtime import Dialogue

    def fail(*args, **kwargs):
        raise OSError("disconnected")

    def reply(n, prompt, cancel):
        if json.loads(prompt)["event"] != "result":
            return '{"speak":false}'
        return '{"speak":true,"text":"verified","evidence":["physical"]}'

    sink = NS(
        cancel=lambda: None, cancel_status=lambda: None, can_say=lambda text: True
    )
    setattr(sink, fault, fail)
    dialogue = stack.enter_context(closing(Dialogue(lambda: reply, lambda *_: True)))
    s = rig(
        tmp_path,
        stack,
        lambda q: "KEEP" if q.kind == "confirm" else "REPLACE\nROTATE 14 100\nEND",
        speaker=sink,
        dialogue=dialogue,
    )
    s.mic.submit("rotate")
    s.loop()
    assert s.supervision.proof and s.env.started == [Rotary(14, 100)]
    assert not dialogue.previous and not dialogue.speaking and not s.last_spoken
    if fault == "say":
        assert s.log.named("reply_output_failed")
    else:
        assert s.log.named("reply_result")[-1]["drop"] == "output_unavailable"


@pytest.mark.parametrize("disable", ["worker_cap", "mode"])
def test_unavailable_remote_cannot_starve_local_patrol(tmp_path, stack, disable):
    far, near = Witness("far"), Witness("near")
    caps = Limits(reviews=0) if disable == "worker_cap" else Limits()
    remote = stack.enter_context(closing(Monitor(tmp_path, far, limits=caps)))
    local = stack.enter_context(closing(Monitor(tmp_path, near, local=True)))
    s = rig(
        tmp_path,
        stack,
        lambda q: "KEEP" if q.kind == "confirm" else "REPLACE\nROTATE 41 100\nEND",
        monitor=remote,
        watch=SemanticWatch("active", local),
        mode="off" if disable == "mode" else "active",
    )
    s.env.ticks = 60
    s.mic.submit("turn")
    s.loop()
    assert local.count and not remote.count and not s.log.named("intervention")
    assert s.supervision.proof and s.env.started == [Rotary(41, 100)]


def test_disabled_speech_and_optional_role_limits_do_not_change_execution(
    tmp_path, stack
):
    from streamrua.v05.runtime import Dialogue

    sink = NS(cancel=lambda: None, cancel_status=lambda: None)

    def never():
        pytest.fail("A disabled reply should not be requested")

    dialogue = stack.enter_context(closing(Dialogue(never)))
    far = Witness("far")
    remote = stack.enter_context(closing(Monitor(tmp_path, far)))
    s = rig(
        tmp_path,
        stack,
        lambda q: "KEEP" if q.kind == "confirm" else "REPLACE\nROTATE 6 100\nEND",
        monitor=remote,
        dialogue=dialogue,
        speaker=sink,
        watch=SemanticWatch("active"),
        limits=Limits(replies=0, reviews=0),
    )
    s.mic.submit("turn")
    s.loop()
    assert not dialogue.count and not remote.count
    assert len(s.env.started) == 1 and s.supervision.proof


def test_multihand_custody_is_per_effector_and_survives_dropouts():
    from streamrua.v05.runtime import MultiHand
    from streamrua.v05.runtime.monitor import Exposure

    memory = MultiHand()

    def reading(x, contact, w):
        return HandReading((x, 0, 0), w, 35, contact)

    samples = {"left": reading(0, "carrying", 25), "right": reading(3, "touch", 40)}
    env = NS(step=0, read_hands=lambda: samples, effectors=lambda move: move)
    left = NS(version=1, seq=7, index=0, move=("left",))
    other = NS(version=2, seq=8, index=0, move=("right",))
    first = memory.update(env, left, "first item", None, 0)
    assert first.effectors["left"].grasp.item == "first item"
    assert first.effectors["right"].grasp is None
    env.step += 1
    samples["right"] = reading(5, "contact", 14)
    both = memory.update(env, other, "second item", None, 0)
    assert both.effectors["left"].grasp is first.grasp
    assert both.effectors["right"].grasp.action == (2, 8, 0)
    assert both.effectors["right"].grasp.item == "second item"
    assert first.custody() != both.custody() and first.contact == both.contact
    assert both.progressed(first) and not both.consistent(first)
    env.step += 1
    del samples["left"]
    missing = memory.update(env, None, "third item", None, 0)
    assert missing.contact == "unknown" and missing.grasp == first.grasp
    assert memory.blocked(left) and not memory.settled(())
    env.step += 1
    samples["left"] = reading(0, "carrying", 24)
    samples["right"] = reading(6, "carrying", 13)
    back = memory.update(env, other, "edited", None, 0)
    assert back.effectors["left"].grasp == first.grasp
    assert back.effectors["right"].grasp == both.effectors["right"].grasp
    assert "left=prior_load" in back.transition("edited")
    a = Exposure(None, 1, 25, 0, (), hand=both)
    b = Exposure(None, 3, 13, 0, (), hand=back)
    assert a.gap_change(b) == 1
    env.step += 1
    samples["left"] = reading(1, "opening", 30)
    memory.update(env, left, "edited", None, 0)
    env.step += 1
    samples["left"] = reading(1, "free", 45)
    final = memory.update(env, left, "edited", None, 0)
    assert final.effectors["left"].last_release == first.grasp
    assert final.effectors["right"].grasp.item == "second item"
    env.step += 1
    samples["right"] = reading(7, "free", 0)
    assert memory.update(env, None, "", None, 0).contact == "lost"
    assert not memory.state.effectors["right"].last_release


def test_group_rejects_invalid_channels_before_any_memory_is_advanced():
    from streamrua.v05.runtime import MultiHand

    hand = MultiHand()
    samples = {k: HandReading((0, 0, 0), 12, 40, "free") for k in ("a", "b")}
    env = NS(step=0, read_hands=lambda: samples, effectors=lambda move: move)
    hand.update(env, None, "", None, 0)
    env.step += 1
    samples["b"] = HandReading((0, float("nan"), 0), 12, 40, "free")
    with pytest.raises(ValueError, match="measurement"):
        hand.update(env, None, "", None, 0)
    assert all(h.state.step == 0 for h in hand.hands.values())
    with pytest.raises(ValueError, match="effector"):
        hand.update(env, NS(move=("wrong",)), "load", None, 0)
    samples["c"] = samples["a"]
    with pytest.raises(ValueError, match="configuration"):
        hand.update(env, None, "", None, 0)


@pytest.mark.parametrize(
    "route,allowed", [("PLAN", True), ("STOP", False), ("UNCLEAR", False)]
)
def test_contextual_goal_has_no_queue_authority(tmp_path, stack, route, allowed):
    def answer(c):
        votes = interpretation(c, scope="NONE")
        votes["route"] = {
            "decision": route,
            "probabilities": {k: float(k == route) for k in jev.ROUTES},
        }
        return votes

    def respond(q):
        assert state(q)["target"] == ""
        assert state(q)["jev_edit"] is None
        return "KEEP" if q.kind == "confirm" else "REPLACE\nROTATE 31 100\nEND"

    s = rig(tmp_path, stack, respond, interpret=answer)
    s.mic.submit("restore what you saw at the beginning")
    if allowed:
        s.loop()
        assert s.env.started == [Rotary(31, 100)]
        assert s.log.named("arbitration")[0]["plan_only"]
    else:
        with pytest.raises(RuntimeError, match="disputed_intent"):
            s.loop()
        assert not s.env.started
    assert not s.log.named("arbitration")[0]["applied"]


@pytest.mark.parametrize("hz", [10, 20, 25])
@pytest.mark.parametrize("hidden", ["hidden_A", "hidden_B"])
def test_registered_trial_does_not_import_privileged_state(tmp_path, stack, hz, hidden):
    """Real controller, fake rotary device and providers. No native physics or model call."""
    from streamrua.v05.release.run import Trial

    class Recorded(Inbox):
        task = NS(is_alive=lambda: False)

        def play(self, turn, clip, *, cancel):
            assert turn == self.submit(clip)

    class Sink(Trace):
        def record(self, state, **fields):
            assert state["secret"] == hidden

    def respond(q):
        assert hidden not in q.prompt
        if q.version == 1:
            assert "unannounced" not in q.prompt
        if q.kind == "confirm":
            return "KEEP"
        return f"REPLACE\nROTATE {30 * q.version} 100\nEND"

    env = Rig()
    env.info = {"hz": hz, "secret": hidden}
    env.state = lambda: {"secret": hidden, "terminal": False}
    controller = Trial(
        tmp_path,
        "generic",
        env,
        Script(tmp_path, respond),
        Recorded(),
        Sink(),
        stack.enter_context(closing(Camera(tmp_path))),
        arbiter=stack.enter_context(closing(jev.Arbiter("active", interpretation))),
        case="d2",
        platform=NS(),
        clips=("start", "unannounced"),
        duration=5,
    )
    controller.period = 1_000_000
    controller.loop()
    assert controller.log.named("task_settled")[0]["version"] == 1
    assert [e["version"] for e in controller.log.named("result_confirmed")] == [1, 2]
    assert [e["trigger"] for e in controller.log.named("cue")] == ["ready", "settled"]
    assert env.started == [Rotary(30, 100), Rotary(60, 100)]
    assert all(
        hidden not in e["evidence"] for e in controller.log.named("arbitration_request")
    )


def test_old_release_origin_can_still_be_recalled_after_eviction():
    from streamrua.v05.runtime.controller import History
    from streamrua.v05.runtime.physical import Grasp, Physical

    hand = Physical(
        0, (0, 0, 0), 50, 100, "free", None, Grasp("old", (2, 7, 0), (0, 0, 0))
    )
    memory = History()
    for i in range(1, 2049):
        memory.remember(i, f"turn {i}", hand)
        memory.executed(NS(version=i), f"ended {i}")
    assert len(memory.checkpoints) <= 66
    rows = {row["version"]: row for row in memory.recall(hand)}
    assert rows[1]["speech"] == "turn 1"
    assert rows[2]["last_outcome"] == "ended 2"
    assert 3 not in rows
    assert memory.first_version == 2017


def test_finished_utterance_cannot_time_out_the_next_armed_input(
    tmp_path, stack, monkeypatch
):
    import streamrua.v05.runtime.controller as control

    s = rig(tmp_path, stack, lambda q: "KEEP", persistent=True)
    s.mic.submit("first")
    s.inputs()
    s.arbiter.job.result(timeout=1)
    previous = s._input_ns
    assert previous and s._intent_ns
    s._arbitrate()
    assert not s.listening and s._input_ns is None and s._intent_ns is None
    s.listening = 2
    # A new capture can be armed by the transport one poll before its first packet.
    monkeypatch.setattr(control, "now", lambda: previous + 90_000_000_000)
    s._check_running()
    s.mic.begin()
    s.inputs()
    with pytest.raises(TimeoutError, match="Unfinished speech"):
        s._check_running()


def test_dialogue_can_use_only_the_two_public_views_when_answering_a_question(
    tmp_path, stack
):
    from streamrua.v05.runtime.dialogue import Dialogue

    evidence = []

    def generate(number, prompt, cancel, *, images):
        evidence.append([im.read_bytes() for im in images])
        assert [p["step"] for p in json.loads(prompt)["observations"]] == [0, 1]
        return json.dumps(
            {"speak": True, "text": "不一样。", "evidence": ["observations"]}
        )

    def check(prompt, text, *, images):
        assert text == "不一样。"
        data = json.loads(prompt)
        assert list(data) == ["observations", "speech", "confirmed", "event", "facts"]
        assert data["speech"][-1] == "变了吗"
        assert [p["step"] for p in data["observations"]] == [0, 1]
        evidence.append([im.read_bytes() for im in images])
        return False

    dialogue = stack.enter_context(
        closing(Dialogue(lambda: generate, check, visual_questions=True))
    )
    s = rig(tmp_path, stack, lambda q: "KEEP", speaker=NS(), dialogue=dialogue)
    s.camera.pump(s.env)
    s.env.step, s.env.angle = 1, 3
    s.camera.pump(s.env)
    # The native calibration packet is not itself a picture, and must never be serialized.
    s.camera.frame = NS(step=1, secret="scene truth")
    s.heard.append("变了吗")
    s.turn_id = 1
    s._feedback("speech", intent="progress")
    dialogue.job.result(timeout=2)
    dialogue.poll(s)
    assert len(evidence) == 2 and evidence[0] == evidence[1]
    assert evidence[0][0] != evidence[0][1]
    assert s.log.named("reply_result")[0]["drop"] == "unverified"
    assert "scene truth" not in s.log.named("reply_request")[0]["prompt"]


def test_review_pairs_public_contact_evidence_with_its_sampling_tick():
    from streamrua.v05.runtime.monitor import Exposure, review_prompt

    env = NS(step=3, contact_readings=lambda: "pressure 7 N", private="future score")
    image = NS(step=1, encoders="motor", sensors="camera", ns=123, rgb="pixels")
    hand = NS(step=3, tcp_mm=(0, 0, 120), gap_mm=25)
    camera = NS(sense=lambda _: image)
    first = Exposure.read(camera, env, hand=hand)
    env.step = hand.step = 6
    env.contact_readings = lambda: "pressure 4 N"
    last = Exposure.read(NS(sense=lambda _: NS(step=5)), env, hand=hand)
    window = NS(first=first, last=last, prompt=lambda local: "local" if local else "remote")
    assert first.describe()["contact_readings"] == "pressure 7 N"
    for local in (True, False):
        prompt = review_prompt(window, local=local)
        assert "Image tick 1, encoder tick 3: pressure 7 N" in prompt
        assert "Image tick 5, encoder tick 6: pressure 4 N" in prompt
        assert "future score" not in prompt
        assert prompt.endswith("local" if local else "remote")


def test_delayed_bilateral_feedback_keeps_the_closing_command_but_touch_is_not_a_grasp():
    memory = PhysicalMemory()
    action = NS(version=5, seq=21, index=3)

    def sample(step, state, drive, command, item):
        return memory.sample(
            step, HandReading((0, 0, 10), 25, drive, state), command, item
        )

    sample(0, "free", 100, None, "")
    closing = sample(1, "closing", 18, action, "hypothesis")
    assert closing.grasp is None and closing.transition("changed") == "closing"
    assert "hypothesis" not in closing.describe("changed")
    touch = sample(2, "touch", 15.000000000000002, action, "hypothesis")
    assert not touch.grasp and not memory.loaded
    load = sample(3, "contact", 15, None, "later intent")
    assert load.grasp.item == "hypothesis" and load.grasp.action == (5, 21, 3)
    measured = sample(4, "contact", 15.000000000000002, None, "later intent")
    assert measured.drive == load.drive and measured.consistent(load)
    assert not sample(5, "contact", 14.99, None, "").consistent(load)


def test_changed_intent_during_closure_does_not_create_or_rename_load():
    hand = PhysicalMemory()
    old = NS(version=2, seq=4, index=1)
    new = NS(version=3, seq=8, index=0)
    for tick, (command, item) in enumerate(((old, "first"), (new, "second"))):
        closing = hand.sample(tick, HandReading((0, 0, 10), 55, 20, "closing"), command, item)
        assert not closing.grasp and not hand.loaded and not closing.last_release
    held = hand.sample(2, HandReading((0, 0, 10), 28, 20, "contact"), new, "second")
    assert held.grasp.item == "first" and held.grasp.action == (2, 4, 1)
    assert held.transition("second") == "prior_load" and hand.loaded
    squeeze = hand.sample(3, HandReading((0, 0, 10), 28, 15, "closing"), new, "second")
    assert squeeze.grasp == held.grasp and hand.loaded


@pytest.mark.parametrize("break_state", ["free", "unknown", "opening"])
def test_retired_closure_does_not_attribute_an_unrelated_later_load(break_state):
    hand = PhysicalMemory()
    action = NS(version=5, seq=21, index=3)
    for index, contact in enumerate(("closing", "touch", break_state, "contact")):
        latest = hand.sample(
            index,
            HandReading((0, 0, 10), 20, 30, contact),
            action if index == 0 else None,
            "first" if index == 0 else "",
        )
    assert latest.grasp.item == "unknown" and latest.grasp.action == (0, 0, -1)
