"""Offline handoff checks. No live policy, task reset or simulation step."""

import json
import os
import threading
import time
from concurrent.futures import Future
from contextlib import closing, nullcontext
from dataclasses import replace
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace as NS
from typing import ClassVar

import numpy as np
import pytest

from streamrua.v05.audit import rows
from streamrua.v05.evidence import Log, Payload, Picture
from streamrua.v05.hearing import Heard
from streamrua.v05.ledger import attempt
from streamrua.v05.libero.handoff import EFFORT, LUNA, PLANNER_LIMIT, REVIEW_LIMIT
from streamrua.v05.libero.handoff.audit import _answers, _commits, _transfer
from streamrua.v05.libero.handoff.runtime import Handoff, Table, limits
from streamrua.v05.libero.motion import parse
from streamrua.v05.libero.review import PairedWindow as Window
from streamrua.v05.libero.review import review_images
from streamrua.v05.model import Reply, Request
from streamrua.v05.protocol import Action
from streamrua.v05.runtime.monitor import (
    Exposure,
    Luna,
    Monitor,
    Report,
)
from streamrua.v05.runtime.parallel import displacement
from streamrua.v05.runtime.speech import Speaker


@pytest.mark.skipif(not os.getenv("V05_LIVE_VIEW_ARCHIVE"), reason="requires a recorded pantry")
def test_shift_visible_in_archived_depth_without_integration():
    from robosuite.utils.binding_utils import MjRenderContextOffscreen, MjSim

    from streamrua.v05.libero.trace import load_sim, restore
    from streamrua.v05.libero.vision import VIEWS, capture, describe

    root = Path(os.environ["V05_LIVE_VIEW_ARCHIVE"])
    if json.loads((root / "meta.json").read_text())["info"].get("layout") != "pantry":
        pytest.skip("Requires the pantry layout")
    model, _ = load_sim(root)
    native = MjSim(model)
    context = MjRenderContextOffscreen(native, device_id=-1)
    context.vopt.geomgroup[:2] = [0, 1]
    context.vopt.sitegroup[:] = 0
    try:
        with (root / "states.jsonl").open() as f:
            state = json.loads(next(f))["state"]
        data = native.data._data
        restore(model, data, state)
        base = data.body("robot0_base")
        origin = np.eye(4)
        origin[:3, :3] = base.xmat.reshape((3, 3))
        origin[:3, 3] = base.xpos
        tcp = np.eye(4)
        tcp[:3, 3] = state["eef"]
        sim = NS(
            model=model,
            data=data,
            rs=NS(sim=native),
            size=512,
            steps=0,
            to_start=np.linalg.inv(origin),
            calibrated_cameras=None,
            tcp=lambda: tcp,
            finger_width=lambda: 0.080,
        )
        table = object.__new__(Table)
        table.sim = sim
        table.motion = NS(robot=NS(level=lambda: -1))
        table.anchor = tcp[:3, 3].copy()
        table.anchor[1] += 0.020

        def measure():
            views = [capture(sim, name) for name in VIEWS]
            _, _, patches = describe(0, [(pin, depth) for _, depth, pin in views])
            return Exposure.read(
                NS(frame=NS(patches=patches), sense=lambda _: None), table, depth=True
            )

        first = measure()
        before = data.time
        events = []
        log = NS(event=lambda tag, **kw: events.append(tag))
        table.perturb(log, 1, True)
        table.perturb(log, 2, True)
        table.perturb(log, 2, True)
        assert events == ["perturb"] and data.time == before
        old, new = displacement(first.surfaces, measure())
        assert new[0] - old[0] == pytest.approx(-64, abs=5)
        assert new[1] == pytest.approx(old[1], abs=5)
    finally:
        native.free()
        del context


class Hand:
    """Encoder fixture. Each command contributes multiple independent samples."""

    step, drive, gap = 0, 100, 80
    shifted = False
    instructions = "cartesian commands"
    parse = staticmethod(parse)
    read_hand = Table.read_hand
    syntax = Table.syntax

    def __init__(self):
        self.info = {"hz": 20, "offline_film": True}
        self.pose = np.eye(4)
        self.pose[:3, 3] = (0.450, 0, 0.26)
        self.sim = NS(tcp=lambda: self.pose, finger_width=lambda: self.gap / 1000)
        self.motion = NS(robot=NS(level=lambda: 1 - self.drive / 50))
        self.started = []

    def state(self):
        return {"audit": "OFFLINE_ONLY", "eef": self.pose[:3, 3].tolist(), "opening_mm": self.gap}

    def start(self, m):
        self.started.append(m)
        self.left = 16
        self.m = m

    def tick(self):
        m = self.m
        goal = np.array([m.x, m.y, m.z]) / 1000
        self.pose[:3, 3] += (goal - self.pose[:3, 3]) / self.left
        self.drive += np.clip(m.grip - self.drive, -10, 10)
        self.gap = max(53, self.drive * 0.8)
        self.left -= 1
        self.step += 1
        return self.left == 0

    def hold(self):
        self.step += 1

    def perturb(self, log, version, active):
        if active and version == 2 and self.m.y < 0:
            self.shifted = True

    def interrupt(self):
        self.left = 0

    def remaining(self):
        return self.left / 20

    def duration(self, *args):
        return 1.0

    def status(self):
        return "segment finished"

    def compatible(self, m):
        return self.drive == m.grip

    def preview(self, m):
        return False


class Inputs:
    task = NS(is_alive=lambda: False)
    ready = ()

    def play(self, turn, text):
        t = time.monotonic_ns()
        self.ready = (
            Heard("speech", turn, t, 0),
            Heard("onset", turn, t, 640, onset=t),
            Heard("final", turn, t, 640, text, t),
        )

    def poll(self):
        items, self.ready = self.ready, ()
        return items


class Captions:
    def __init__(self):
        self.texts = []

    def say(self, text, **fields):
        self.texts.append((fields["kind"], text))

    def can_say(self, text):
        return True

    def cancel(self):
        pass

    def cancel_status(self):
        pass


class View:
    latest_step = -1
    first = None

    def pump(self, env):
        import hashlib
        from io import BytesIO

        from PIL import Image

        photo = Image.new("RGB", (2, 1), color=(int(env.shifted), 0, 0))
        stream = BytesIO()
        photo.save(stream, format="PNG")
        ready = Future()
        ready.set_result(Payload(stream.getvalue(), 0))
        self.latest_step = env.step
        self.frame = NS(
            ns=time.monotonic_ns(),
            step=env.step,
            patches=[
                {"x": 554 if env.shifted else 618, "y": -220, "dx": 52, "dy": 53, "high": 141},
                {"x": 515, "y": 236, "dx": 139, "dy": 156, "high": 154},
                {"x": 690, "y": 72, "dx": 52, "dy": 53, "high": 141},
            ],
        )
        self.current = Picture(
            env.step,
            self.frame.ns,
            "depth",
            "encoders",
            hashlib.sha256(photo.tobytes()).hexdigest(),
            ready,
        )
        self.first = self.first or self.current

    def sense(self, env):
        return self.current


def action(x, y, z, grip, guard=False, version=1, seq=1, index=0):
    line = f"MOVE {x} {y} {z} 90 0 0 40 {grip}"
    return Action(version, seq, index, ("GUARD " if guard else "") + line, parse(line))


def program(*positions, stop="OBSERVE"):
    return "\n".join(["REPLACE", *(action(*p).line for p in positions), stop])


def planner_state(prompt):
    return next((json.loads(v) for v in prompt.splitlines() if v.startswith('{"request":')), {})


def intent_packet(c, label, item=None):
    from streamrua.v05.runtime.jev import INTENTS, SCOPE, references

    options = references(c.text)
    first = last = "CURRENT"
    if item:
        n = c.text.index(item)
        first, last = f"P{n}", f"P{n + len(item) - 1}"

    def scores(keys, selected):
        return {"decision": selected, "probabilities": {k: float(k == selected) for k in keys}}

    return {
        "intent": scores(INTENTS, label),
        "scope": scores(SCOPE, "NEW" if item and item != c.prior_goal else "CURRENT"),
        "first": scores(options, first),
        "last": scores(options, last),
    }


class RecordedIntents:
    """Annotated model outputs for offline timing and permission tests only."""

    mode = "active"
    job = None
    result = None

    def offer(self, c):
        from streamrua.v05.runtime.jev import decide

        labels = {
            CLIPS[0]: ("REPLACE", "橙汁"),
            CLIPS[1]: ("QUESTION", None),
            CLIPS[2]: ("REPLACE", "牛奶"),
            "先别放": ("HOLD", None),
            "暂停": ("HOLD", None),
            "改拿茶盒": ("REPLACE", "茶盒"),
            "现在改拿茶盒": ("REPLACE", "茶盒"),
            "换成酸奶": ("REPLACE", "酸奶"),
            "继续": ("KEEP", None),
        }
        self.result = decide(c, lambda c: intent_packet(c, *labels[c.text]))

    def poll(self):
        result, self.result = self.result, None
        return result


class Planner:
    """Deterministic replies only. No access to the fixture or future inputs."""

    def __init__(self, **kwargs):
        self.metadata = {}
        self.turn = {"status": "completed", "resume": False}

    def prepare_request(self, *args):
        pass

    def stream(self, prompt, image, cancel):
        assert "OFFLINE_ONLY" not in prompt
        if "Reply READY only" in prompt:
            yield "READY"
        elif planner_state(prompt).get("request") in ("candidate", "repair", "recheck"):
            yield program(
                (554, -220, 200, 100),
                (554, -220, 113, 100, True),
                (554, -220, 113, 0, True),
                (554, -220, 240, 0),
                (515, 236, 245, 0),
                (515, 236, 130, 0, True),
                (515, 236, 130, 100, True),
                (515, 236, 260, 100),
                stop="END",
            )
        elif planner_state(prompt).get("transition") == "prior_load":
            yield program((690, 72, 113, 0, True), (690, 72, 113, 100, True), (690, 72, 205, 100))
        elif "New user instruction" in prompt and "橙汁" in prompt:
            yield program(
                (690, 72, 200, 100),
                (690, 72, 113, 100, True),
                (690, 72, 113, 0, True),
                (690, 72, 240, 0),
            )
        elif (planner_state(prompt).get("physical", {}).get("last_release") or {}).get(
            "item"
        ) == "橙汁":
            yield program(
                (618, -220, 200, 100), (618, -220, 113, 100, True), (618, -220, 113, 0, True)
            )
        else:
            yield "KEEP"

    def close(self):
        pass


class Reviewer:
    model = LUNA
    metadata: ClassVar = {"effort": EFFORT}

    def review(self, number, prompt, image, cancel):
        if "NOT_PLACED" in prompt:
            assert len(image) == 4 and all(x.data.startswith(b"\x89PNG") for x in image)
        else:
            assert image.data.startswith(b"\xff\xd8")
        assert "OFFLINE_ONLY" not in prompt
        if "Transition prior_load." in prompt:
            assert "hypothesis 橙汁" in prompt and "Current request 牛奶" in prompt
            return "CONSISTENT"
        if "Anonymous depth surface" in prompt:
            return "SHIFT"
        return "PLACED"

    def close(self):
        pass


CLIPS = ("帮我把橙汁放进篮子里", "你拿到了吗", "等等我想要牛奶")


@pytest.mark.parametrize(
    "commit, unavailable",
    [("turn", False), ("line", False), ("line", "timeout"), ("line", "ALIGNED")],
)
def test_complete_handoff_replay(tmp_path, monkeypatch, commit, unavailable):
    from streamrua.v05.libero.handoff import runtime
    from streamrua.v05.libero.handoff.audit import _review_chain
    from streamrua.v05.model import Inference
    from streamrua.v05.provenance import trace

    monkeypatch.setattr(runtime, "EDIT_DELAY_NS", 0)
    arm, voice = Hand(), Captions()

    class Segments(Planner):
        def stream(self, prompt, image, cancel):
            if "Your NEXT." in prompt:
                yield "KEEP"
                return
            if (
                (planner_state(prompt).get("physical", {}).get("last_release") or {}).get("item")
                == "橙汁"
                and "Inspect the actual result" in prompt
                and not arm.shifted
            ):
                # A sequence of short high segments used to invalidate every
                # review while the low descent alone was interlocked.
                yield program(
                    (672, 0, 218, 100),
                    (654, -74, 212, 100),
                    (636, -147, 206, 100),
                    (618, -220, 200, 100),
                    (618, -220, 115, 100, True),
                    stop="NEXT",
                )
                return
            yield from super().stream(prompt, image, cancel)

    class Review(Reviewer):
        def review(self, number, prompt, image, cancel):
            if "Anonymous depth surface" in prompt:
                # 76 ticks correspond to the longest captured 3.793 s call at 20 Hz.
                end = arm.step + 76
                deadline = time.monotonic() + 3
                while arm.step < end:
                    assert time.monotonic() < deadline
                    cancel.wait(0.001)
                if unavailable == "timeout":
                    raise TimeoutError("offline test")
                if unavailable:
                    return unavailable
            return super().review(number, prompt, image, cancel)

    with (
        closing(Log(tmp_path)) as log,
        closing(Inference(tmp_path, Segments)) as model,
        closing(Monitor(tmp_path, Review())) as monitor,
    ):
        s = Handoff(
            tmp_path,
            "libero",
            arm,
            model,
            Inputs(),
            log,
            View(),
            clips=CLIPS,
            speaker=voice,
            arbiter=RecordedIntents(),
            monitor=monitor,
            mode="active",
            commit=commit,
        )
        s.period = 3_000_000
        s.loop()
    events = rows(tmp_path / "events.jsonl")
    states = rows(tmp_path / "states.jsonl")
    finals = [r for r in events if r["event"] == "final"]
    assert [r["version"] for r in finals] == [1, 1, 2]
    assert [r["turn_id"] for r in finals] == [1, 2, 3]
    assert finals[1]["physical"]["grasp"] == finals[2]["physical"]["grasp"]
    assert finals[2]["transition"] == "prior_load"
    assert not any(r["event"] == "rejected" for r in events)
    [freeze] = (r for r in events if r["event"] == "freeze")
    [review] = (r for r in events if r["event"] == "review" and r["purpose"] == "approach")
    assert review["key"] == review["current"] and review["key"]["phase"] == "hold"
    assert review["exposures"][0] > freeze["step"]
    assert review["step"] - freeze["step"] >= 76
    assert all(r["hold"] for r in states[freeze["step"] + 1 : review["step"] + 1])
    assert not any(m.x in (618, 636) for m in arm.started)
    assert s.requests <= 10 and 1 <= monitor.count <= REVIEW_LIMIT
    disputed = unavailable == "ALIGNED"
    assert s.repairs == int(not disputed) and s.hand.state.last_release.item == "牛奶"
    assert [m.x for m in arm.started if m.grip == 0 and m.z == 113] == [690, 690, 554]
    assert not voice.texts and s.supervision.proof
    assert _commits(events, commit)
    audit = trace(tmp_path, events, states, [finals[0], finals[-1]], parse)
    assert audit["executed"] == len(arm.started)
    frames = review_frames(tmp_path)
    from streamrua.v05.libero.handoff.audit import _recovery_chain

    recovery = _recovery_chain(events, states, "active")
    assert recovery["confirmed"] and recovery["incidents"][0]["status"] == "grip_restored"
    [incident] = recovery["incidents"]
    assert 0 < incident["request_to_control_ms"][0] <= incident["first_control_ms"]
    [draft] = [e for e in events if e["event"] == "dispatch" and e["kind"] == "candidate"]
    assert draft["step"] < review["step"]
    assert not any(
        e["event"] in ("decision", "line", "start")
        and e.get("seq") == draft["seq"]
        and (disputed or e["ns"] < review["ns"])
        for e in events
    )
    chain = _review_chain(tmp_path, events, frames, states, "active")
    assert chain["repairs"] == int(not disputed)
    assert chain["corrected_steps"] == incident["control_steps"]
    assert chain["rechecks"] == chain["reconfirmed"] == int(disputed)
    if disputed:
        bad = [dict(e, step=0) if e["event"] == "correction_tick" else e for e in events]
        with pytest.raises(ValueError, match="Unexecuted correction"):
            _review_chain(tmp_path, bad, frames, states, "active")
    if not unavailable:
        # Mutate only the in-memory copy. A correct final pose cannot
        # legitimize early queue access or a nonexistent physical correction.
        early = next(e for e in events if e["event"] == "line" and e["seq"] == draft["seq"])
        bad = list(events)
        bad.remove(early)
        bad.insert(bad.index(review), early)
        with pytest.raises(ValueError, match="Provisional plan"):
            _review_chain(tmp_path, bad, frames, states, "active")
        bad = [dict(e, step=0) if e["event"] == "correction_tick" else e for e in events]
        with pytest.raises(ValueError, match="did not execute"):
            _recovery_chain(bad, states, "active")
        bad = [dict(e, exposures=[0, 1]) if e["event"] == "recovery_request" else e for e in events]
        with pytest.raises(ValueError, match="fresh observations"):
            _recovery_chain(bad, states, "active")
        bad = [dict(e, target="other") if e["event"] == "result_confirmed" else e for e in events]
        with pytest.raises(ValueError, match="result proof"):
            _recovery_chain(bad, states, "active")


def review_frames(tmp_path):
    frames = {}
    for path in tmp_path.glob("*/*/review.json"):
        record = json.loads(path.read_text())
        for label in ("first", "last"):
            view = record[label]
            frames[view["step"]] = {
                "freeze_ns": [view["captured_ns"]],
                "measurements": view["sensors"],
                "rgb": view["rgb"],
            }
    return frames


def session(commit="line", mode="active"):
    arm, view = Hand(), View()
    view.pump(arm)
    events = []
    log = NS(event=lambda tag, **kw: events.append(dict(event=tag, ns=time.monotonic_ns(), **kw)))
    s = Handoff(
        None,
        "libero",
        arm,
        None,
        Inputs(),
        log,
        view,
        clips=CLIPS,
        speaker=Captions(),
        arbiter=RecordedIntents(),
        monitor=None,
        mode=mode,
        commit=commit,
    )
    s.events = events
    s.hand.sample(0, (690, 72, 113), 80, 100, None, "")
    s.version = s.turn_id = 1
    s.memory.hear(1, CLIPS[0])
    s.target = s.targets[1] = "橙汁"
    s.current = Request(1, 1, "speech", "", view.current, 0, Path("."), 0)
    s.parser = s._program()
    return s


def load_juice(s):
    s.env.drive, s.env.gap = 0, 53
    close = action(690, 72, 113, 0, True, seq=32)
    for i, width in enumerate((67, 56, 53, 53, 53, 53), 1):
        s.hand.sample(i, (690, 72, 113), width, 0, close, "橙汁")
    assert s.hand.state.contact == "contact"
    s.last = action(690, 72, 180, 0, seq=32, index=1)
    s.driving = True
    s.hand.sample(7, (690, 72, 180), 53, 0, s.last, "橙汁")
    assert s.hand.state.contact == "carrying"


def user(s, text):
    s.listening = s.turn_id + 1
    s.mic.play(s.listening, text)
    s.inputs()
    if isinstance(s.arbiter, RecordedIntents):
        s._arbitrate()


def test_physical_grasp_survives_question_replacement_and_pause():
    s = session()
    load_juice(s)
    prior, owner, request = s.hand.state, s.owner(), s.current
    user(s, CLIPS[1])
    assert s.owner() == owner and s.current is request and not s.confirmed
    user(s, CLIPS[2])
    assert s.version == 2 and s.turn_id == 3
    assert s.hand.state is prior and prior.grasp.action == (1, 32, 0)
    assert s.hand.state.transition(s.target) == "prior_load"
    assert not s._admitted(action(690, 72, 200, 0))
    assert s._admitted(action(690, 72, 200, 0, version=2))
    s.waiting = False
    premature = action(690, 72, 180, 100, True, version=2)
    new_pick = action(554, -220, 113, 0, True, version=2)
    for cmd in (premature, new_pick):
        assert not s._admitted(cmd) and not s._previewable(cmd)
    lower = action(690, 72, 113, 0, True, version=2)
    assert s._admitted(lower)
    assert not s._admitted(action(690, 72, 80, 0, True, version=2))
    s.hand.sample(8, (690, 72, 113), 53, 0, lower, "牛奶")
    assert s.hand.state.grasp is prior.grasp
    release = action(690, 72, 113, 100, True, version=2)
    assert s._admitted(release)
    s.hand.sample(9, (690, 72, 113), 56, 30, release, "牛奶")
    assert s.hand.state.grasp.item == "橙汁"
    assert s.hand.state.released_at_mm is None
    s.env.drive = 100
    s.hand.sample(10, (690, 72, 113), 75, 100, release, "牛奶")
    assert s.hand.state.grasp is None and s.hand.state.last_release.item == "橙汁"
    assert s.hand.state.released_at_mm == (690, 72, 113)
    assert not s._admitted(new_pick) and not s._admitted(action(554, -220, 180, 100))
    assert s._admitted(action(690, 72, 190, 100, version=2))


def test_pause_preserves_contact_and_invalidates_late_repair():
    s = session()
    load_juice(s)
    prior = s.hand.state
    q = s.current
    q.kind = "repair"
    s.repair_seq = q.seq
    user(s, "先别放")
    assert s.paused and not s.driving and q.cancel.is_set() and s.hand.state is prior
    assert not s._admitted(action(690, 72, 113, 0))
    assert s.repair_seq is None
    s.model = NS(poll=lambda: [Reply(q, time.monotonic_ns(), "delta", {"text": "REPLACE\n"})])
    s.collect()
    assert s.events[-1]["stale"] and s.paused and not s.pending


@pytest.mark.parametrize("gap", [72.4, 68.1])
def test_withdrawal_waits_for_encoder_lag_with_a_bound(gap):
    s = session()
    load_juice(s)
    user(s, CLIPS[2])
    s.waiting = s.driving = False
    at = (690, 72, 113)
    lower = action(*at, 0, True, version=2)
    release = action(*at, 100, True, version=2)
    s.hand.sample(8, at, 53, 0, lower, "牛奶")
    s.hand.sample(9, at, 68.1, 100, release, "牛奶")
    s.env.drive = 100
    s.env.step = s.after = 9
    s.pending.append(action(690, 72, 200, 100, version=2))
    s._start()
    assert not s.driving and s.pending and not s.invalid
    for step in range(10, 15):
        s.env.step = step
        s.hand.sample(step, at, gap, 100, None, "")
        s._start()
        if s.driving:
            break
    if gap >= 70:
        assert s.driving and s.env.step == 10 and s.hand.state.last_release.item == "橙汁"
    else:
        assert not s.driving and s.invalid and not s.pending
        assert s.hand.state.grasp.item == "橙汁" and s.terminal == "OBSERVE"


@pytest.mark.parametrize("policy", ["line", "turn"])
def test_whole_turn_buffers_only_complete_lines_and_revokes_on_edit(policy):
    s = session(policy)
    s.last, s.driving = action(690, 72, 190, 100), True
    s._consume("REPLACE\nMOVE 617", False, 1)
    assert s.driving and not s.pending
    s._consume(" -220 185 90 0 0 40 100\nEND\n", False, 2)
    if policy == "turn":
        assert s.driving and not s.pending and s.staged
        user(s, CLIPS[2])
        assert s.driving and not s.pending and not s.staged
        assert not any(e["event"] == "interrupt" for e in s.events)
    else:
        assert not s.driving and len(s.pending) == 1


def test_cancelled_and_malformed_turn_never_becomes_executable():
    s = session("turn")
    s.camera.latest_step = -1  # No fresh frame for a subsequent recovery dispatch.
    s._consume("REPLACE\nMOVE 500 0 200 90 0 0 40 100\n", False, 10)
    q = s.current
    q.ended = True
    s.model = NS(poll=lambda: [Reply(q, 11, "finish", {})])
    s.collect()
    assert not s.pending and not s.staged and s.invalid
    with pytest.raises(ValueError, match="commit"):
        _commits(
            [
                {"event": "parsed", "seq": 1, "index": 0, "line": "m", "ns": 2, "received": 1},
                {"event": "line", "seq": 1, "index": 0, "line": "m", "ns": 3, "received": 1},
            ],
            "turn",
        )


def test_recheck_requires_live_depth_and_rejects_superseded_evidence():
    from streamrua.v05.runtime.risk import Incident

    for line in [(618, -220, 200, 100), (554, -220, 113, 100), (554, -220, 200, 0)]:
        s = session()
        s.current.kind = "recheck"
        s.supervision.incident = Incident(
            1, s.version, "shift", 0, phase="planning", seq=s.current.seq
        )
        s.displaced_from = (618, -220)
        s.frozen = True
        with pytest.raises(ValueError, match="current depth evidence"):
            s._consume(program(line), True, 10)
        assert s.frozen and not s.pending


def test_final_inspection_at_budget_never_spends_an_extra_request():
    s = session()
    s.requests = PLANNER_LIMIT
    s.terminal = "END"
    s.last = action(515, 236, 255, 100)
    s._request("observe")
    assert s.verified_seq == s.last.seq and s.requests == PLANNER_LIMIT
    with pytest.raises(RuntimeError, match="budget"):
        s._request("repair")


@pytest.mark.parametrize("prior_version", [1, 2])
def test_late_lines_and_finish_cannot_replace_a_running_correction(prior_version):
    s = session()
    old = replace(s.current, version=prior_version)
    s.version = 2
    s.current = Request(2, 2, "repair", "", s.camera.current, 1, Path("."), 0)
    s.driving = True
    s.last = action(554, -220, 200, 100, version=2, seq=2)
    owner = s.owner()
    late = program((690, 72, 200, 100), stop="END")
    s.model = NS(
        poll=lambda: [Reply(old, 10, "delta", {"text": late}), Reply(old, 11, "finish", {})]
    )
    s.collect()
    assert [e["stale"] for e in s.events] == [True, True]
    assert s.owner() == owner and s.driving and not s.pending


def window(s):
    ready = Future()
    ready.set_result(s.camera.current.ready.result())
    stamp = time.monotonic_ns() - 100
    a, b = (
        Exposure(
            Picture(i, stamp + i, "depth", "encoders", "hash", ready),
            i,
            80,
            200,
            ((553, -220, 52, 53, 141),),
        )
        for i in (4, 9)
    )
    change = ((617, -220), (553, -220))
    return Window(
        s.owner(), tuple(s.memory.utterances), "MOVE", a, b, s.hand.state, s.target, change=change
    )


def test_final_inspection_preserves_both_native_cameras_at_both_times(tmp_path):
    import base64
    import hashlib
    from io import BytesIO

    from PIL import Image

    w = window(session())
    colors = [(25, 40, 90), (100, 80, 50)]

    def exposure(v, color):
        image = Image.new("RGB", (1024, 512))
        image.putpixel((0, 0), color)
        image.putpixel((512 + 387, 241), color)
        data = BytesIO()
        image.save(data, format="PNG")
        ready = Future()
        ready.set_result(Payload(data.getvalue(), 0))
        return replace(
            v,
            picture=replace(v.picture, ready=ready),
            surfaces=((515, 236, 139, 156, 154),),
            pixels=((387, 241),),
        )

    w = replace(
        w,
        first=exposure(w.first, colors[0]),
        last=exposure(w.last, colors[1]),
        physical=replace(w.physical, released_at_mm=(515, 236, 144)),
    )
    assert w.purpose == "approach" and not w.split
    w = replace(w, change=None)
    assert w.split and w.focus == (None, None)
    assert "俯视" in w.prompt() and "侧视" in w.prompt()
    assert replace(w, last=replace(w.last, pixels=(), surfaces=())).split
    assert not replace(w, key=replace(w.key, transition="prior_load")).split

    sent = []
    reviewer = NS(
        review=lambda n, p, data, c: sent.extend(data) or "PLACED",
        close=lambda: None,
        model=LUNA,
        metadata={"effort": EFFORT},
    )
    with closing(Monitor(tmp_path, reviewer, limits=limits(False))) as monitor:
        assert monitor.offer(w)
        assert monitor.job.result(timeout=4).verdict == "PLACED"
    inputs = Luna._inputs(object.__new__(Luna), "verify", tuple(sent))
    directory = tmp_path / "reviews/01"
    record = json.loads((directory / "review.json").read_text())
    assert record["split"] and len(inputs) == 5
    contents = []
    for i, image in enumerate(inputs[1:]):
        prefix, encoded = image["url"].split(",")
        assert prefix == "data:image/png;base64" and image["detail"] == "low"
        raw = base64.b64decode(encoded)
        name = ("first", "last")[i // 2]
        camera = ("overhead", "side")[i % 2]
        assert (directory / f"{name}-{camera}.png").read_bytes() == raw
        contents.append(raw)
        with Image.open(BytesIO(raw)) as view:
            assert view.size == (512, 512)
            assert view.getpixel((387, 241) if i % 2 else (0, 0)) == colors[i // 2]
    assert record["wire_sha256"] == hashlib.sha256(b"".join(contents)).hexdigest()
    assert list(review_images(directory, w.focus, split=True).values()) == contents
    # Sealed localized views still reproduce with their own wire protocol.
    crops = review_images(directory, [(387, 241)] * 2, True, overview=True)
    assert list(crops) == ["first-detail.png", "last-detail.png", "context.jpg"]
    for raw, color in zip(list(crops.values())[:2], colors, strict=True):
        with Image.open(BytesIO(raw)) as crop:
            assert crop.size == (224, 224) and crop.getpixel((112, 112)) == color


def test_old_review_does_not_interrupt_valid_motion_or_reset_risk():
    s = session()
    w = window(s)
    stamp = time.monotonic_ns()
    report = Report(1, w, stamp, stamp, "SHIFT")
    assert report.reject_reason(s.owner(), -1, stamp) == ""
    assert report.reject_reason(s.owner(), w.last.picture.ns, stamp) == "duplicate_or_out_of_order"
    assert report.reject_reason(s.owner(), -1, stamp + 7_000_000_000) == "expired"
    assert report.reject_reason(replace(w.key, seq=123), -1, stamp) == "owner_changed"
    assert report.reject_reason(replace(w.key, epoch=123), -1, stamp) == "owner_changed"
    s.epoch += 1
    s.frozen = True
    s.monitor = NS(poll=lambda: report, continue_if_current=lambda *args: None)
    s._review()
    assert s.frozen and s.reviewed_ns == -1 and not s.repairs
    assert s.events[-1]["drop"] == "owner_changed"


def test_expired_window_does_not_inherit_prior_token_timings_or_usage(tmp_path):
    w = window(session())
    first = replace(
        w.first, picture=replace(w.first.picture, ns=time.monotonic_ns() - 7_000_000_000)
    )
    reviewer = NS(
        review=lambda *a: pytest.fail("Expired request sent"),
        first_token_ns=1,
        turn={"usage": {"outputTokens": 7}},
        close=lambda: None,
    )
    with closing(Monitor(tmp_path, reviewer, limits=limits(False))) as monitor:
        assert monitor.offer(replace(w, first=first))
        report = monitor.job.result(timeout=3)
    assert report.error == "TimeoutError: Expired before dispatch"
    record = json.loads((tmp_path / "reviews/01/review.json").read_text())
    assert record["first_token_ns"] is None and record["usage"] is None


@pytest.mark.parametrize(
    "verdict, mode, height, reply",
    [
        ("PLACED", "active", 210, "uncertain"),
        ("NOT_PLACED", "active", 210, "uncertain"),
        ("UNKNOWN", "active", 210, "uncertain"),
        ("PLACED", "active", 145, "uncertain"),
        ("PLACED", "shadow", 210, "uncertain"),
    ],
)
def test_luna_alone_can_neither_certify_nor_revoke_completion(
    tmp_path, verdict, mode, height, reply
):
    s = session(mode=mode)
    load_juice(s)
    s.driving = False
    release = action(515, 236, 140, 100, True)
    s.hand.sample(8, (515, 236, 140), 75, 100, release, s.target)
    s.last = action(515, 236, 210, 100)
    s.hand.sample(9, (515, 236, 210), 80, 100, s.last, s.target)
    s.env.step = 9
    s.camera.pump(s.env)
    w = window(s)
    s.views.extend((replace(w.first, tcp_z_mm=height), w.last))
    reviewer = NS(review=lambda *args: verdict, close=lambda: None)
    with closing(Monitor(tmp_path, reviewer, limits=limits(False))) as monitor:
        s.monitor = monitor
        s.model = NS(submit=lambda **kw: Request(seq=2, folder=tmp_path, **kw))
        s.turn_id = s.count
        s.quiet = s.settle
        s.supervision.after_tick()
        if monitor.job:
            monitor.job.result(timeout=3)
            s._review()
        s._conclusion()
        assert monitor.count == int(height >= 200)
        if verdict != "PLACED":
            assert not s.frozen and s.supervision.incident is None
            assert s.supervision.revisit and not s.views
    assert not s.speaker.texts and not s.supervision.proof


def test_shadow_cannot_intervene_and_bad_review_is_not_authority(tmp_path):
    s = session(mode="shadow")
    w = window(s)
    stamp = time.monotonic_ns()
    report = Report(1, w, stamp, stamp, "SHIFT")
    s.monitor = NS(poll=lambda: report, continue_if_current=lambda *args: None)
    s._review()
    assert not s.frozen and not s.repairs and s.events[-1]["drop"] == ""
    reviewer = NS(review=lambda *a: "REPLACE\nMOVE", close=lambda: None)
    with closing(Monitor(tmp_path, reviewer, limits=limits(False))) as monitor:
        assert monitor.offer(w)
        monitor.job.result(timeout=3)
        report = monitor.poll()
        assert report.verdict == "UNKNOWN" and report.error
        assert report.reject_reason(w.key, -1, time.monotonic_ns()) == "unavailable"


def test_only_one_inflight_and_latest_pending_and_result_reservation(tmp_path):
    s = session()
    w = window(s)
    started, resume = threading.Event(), threading.Event()

    def review(*args):
        started.set()
        assert resume.wait(timeout=2)
        return "UNKNOWN"

    reviewer = NS(review=review, close=lambda: None)
    with closing(Monitor(tmp_path, reviewer, limits=limits(False))) as monitor:
        try:
            monitor.offer(w)
            assert started.wait(timeout=2)
            latest = replace(w, line="new")
            monitor.offer(w)
            monitor.offer(latest)
            assert monitor.count == 1 and monitor.pending is latest
        finally:
            resume.set()
        monitor.job.result(timeout=2)
        monitor.poll()
        monitor.continue_if_current(w.key, -1)
        assert monitor.job.result(timeout=2).window is latest
        monitor.poll()
        monitor.count = REVIEW_LIMIT - 1
        assert not monitor.offer(w)
        assert monitor.offer(replace(w, change=None))
        assert not monitor.offer(w)


def test_luna_wire_is_model_pinned_none_and_tool_free(monkeypatch):
    from streamrua.bench.astra import Astra

    def init(actor, *, model, effort, **opts):
        actor.metadata = {"model": model, "effort": effort}
        actor.model, actor.timeout, actor._thread = model, 2, "review"
        actor.turn = {}

    monkeypatch.setattr(Astra, "__init__", init)
    actor = Luna(fast=True)
    wire = []
    actor._rpc = lambda method, params: wire.append((method, params)) or {"turn": {"id": "t"}}
    replies = iter(
        [
            {
                "method": "item/agentMessage/delta",
                "params": {"threadId": "review", "delta": "SHIFT"},
            },
            {
                "method": "turn/completed",
                "params": {"threadId": "review", "turn": {"id": "t", "status": "completed"}},
            },
        ]
    )
    actor._next = lambda timeout: next(replies)
    image = Payload(b"exposure", 0)
    assert actor.review(1, "judge", image, threading.Event()) == "SHIFT"
    [(method, params)] = wire
    assert method == "turn/start" and params["model"] == LUNA == "gpt-6-luna"
    assert params["effort"] == EFFORT == "none"
    assert params["serviceTier"] == "priority"
    assert [item["type"] for item in params["input"]] == ["text", "image"]
    assert params["input"][1]["detail"] == "low" and actor.first_token_ns

    actor._work = NS(name="/tmp")

    def downgraded(method, params):
        assert method == "thread/start" and params["ephemeral"]
        assert params["serviceTier"] == "priority"
        assert params["config"] == {"model_reasoning_effort": "none"}
        return {"model": LUNA, "reasoningEffort": "low"}

    actor._rpc = downgraded
    with pytest.raises(RuntimeError, match="reasoning effort none"):
        actor._start()
    actor._rpc = lambda *args: {"model": LUNA, "reasoningEffort": "none", "serviceTier": "default"}
    with pytest.raises(RuntimeError, match="service tier"):
        actor._start()


def test_barge_in_discards_late_audio_and_recording_is_not_a_speaker(tmp_path):
    ready, release = threading.Event(), threading.Event()

    def synth(text):
        if text == "旧回答":
            ready.set()
            assert release.wait(timeout=2)
        return b"\x00\x20" * 320

    with (
        closing(Log(tmp_path)) as log,
        closing(Speaker(tmp_path, log, NS(speak=synth), "record")) as speaker,
    ):
        try:
            speaker.say("旧回答", turn_id=1, version=1, step=1, kind="ack")
            assert ready.wait(2)
            speaker.cancel()
            speaker.say("新回答", turn_id=2, version=2, step=2, kind="ack")
        finally:
            release.set()
    events = rows(tmp_path / "events.jsonl")
    output = _answers(tmp_path, events, [{"final_ns": 1, "onset_ns": 0}] * 2)
    assert output[0]["cancelled"] and output[0]["samples"] == 0
    assert output[1]["samples"] == 320
    assert not any(answer["sent_to_speaker"] for answer in output)


def test_recorded_barge_in_matches_the_cancelled_clause_to_the_input_packet(tmp_path):
    from streamrua.v05.hearing import Listener
    from streamrua.v05.release.score import _interruption, _voices
    from streamrua.v05.runtime.speech import write_wav

    voiced = threading.Event()
    messages = []

    def record(tag, **fields):
        messages.append(dict(event=tag, ns=time.monotonic_ns(), **fields))
        if tag == "voiced":
            voiced.set()

    pcm = b"\x00\x20" * 16000
    clip = tmp_path / "turn.wav"
    write_wav(clip, pcm[:3200])
    receiver = NS(meta={}, accept=lambda _: "输入", close=lambda: None)
    with (
        closing(Speaker(tmp_path, NS(event=record), NS(speak=lambda _: pcm), "record")) as speaker,
        closing(Listener(tmp_path, lambda: receiver)) as mic,
    ):
        speaker.say("回答", turn_id=0, version=0, step=0, kind="speech")
        assert voiced.wait(2)
        mic.play(1, clip, cancel=speaker.stop)
        mic.task.join(2)
        assert not mic.task.is_alive()

    info = json.loads((tmp_path / "audio/1.json").read_text())
    played, = (e for e in messages if e["event"] == "playback")
    assert info["onset_ns"] <= info["stop_signal_ns"] == played["stop_signal_ns"]
    start, _, n = played["intervals"][0]
    result = _interruption(
        played, list(_voices(pcm[:2*n], start)), info,
        list(_voices(pcm[:3200], info["start_ns"])),
    )
    assert result["input_stop_signal_ns"] == info["stop_signal_ns"]
    assert result["voice_overlap_ms"] > 0
    assert 0 <= result["after_detection_ms"] <= result["interrupted_output_ms"]


def test_single_ticket_shared_by_both_commit_policies(tmp_path):
    from streamrua.v05.libero.handoff.audit import inspect_take

    settings = {
        "showcase": True,
        "task": "handoff",
        "commit_policy": "turn",
        "supervisor": LUNA,
        "effort": EFFORT,
    }
    with pytest.raises(RuntimeError, match="offline"), attempt(tmp_path, "libero", settings):
        raise RuntimeError("offline")
    result = inspect_take(tmp_path / "showcase/handoff")
    assert not result["success"] and result["interrupted"]["detail"] == "offline"
    with (
        pytest.raises(RuntimeError, match="single"),
        attempt(tmp_path, "libero", dict(settings, commit_policy="line")),
    ):
        pytest.fail("Spent case was retried")
    with pytest.raises(ValueError), attempt(tmp_path, "dojo", settings):
        pytest.fail("Ran outside LIBERO")


def test_retry_is_bound_to_one_sealed_failure(tmp_path):
    from streamrua.bench.recorder import hashfile
    from streamrua.v05.ledger import handoff_limit

    settings = {"showcase": True, "task": "handoff", "commit_policy": "line"}
    with pytest.raises(TimeoutError), attempt(tmp_path, "libero", settings) as original:
        raise TimeoutError("missing evidence")
    parent = tmp_path / "showcase"
    marker = parent / "handoff-2.approved"
    marker.write_text("not the receipt")
    assert handoff_limit(parent) == 1
    with pytest.raises(RuntimeError, match="single"), attempt(tmp_path, "libero", settings):
        pytest.fail("unapproved retry")
    digest = hashfile(original / "receipts.json")
    marker.write_text(digest)
    assert handoff_limit(parent) == 2
    with attempt(tmp_path, "libero", settings) as second:
        assert second == parent / "handoff-2"
        ticket = json.loads((second / "ticket.json").read_text())
        assert ticket["attempt"] == ticket["cap"] == 2 and ticket["settings"]["retry_of"] == digest
    with pytest.raises(RuntimeError, match="retry"), attempt(tmp_path, "libero", settings):
        pytest.fail("third attempt")
    assert hashfile(original / "receipts.json") == digest


def test_closed_loop_slot_requires_sealed_predecessor_both_models_and_separate_approval(tmp_path):
    from streamrua.bench.recorder import hashfile
    from streamrua.v05.ledger import handoff_limit
    from streamrua.v05.libero.handoff.audit import inspect_take

    settings = {
        "task": "handoff",
        "showcase": True,
        "commit_policy": "line",
        "supervisor": LUNA,
        "effort": EFFORT,
    }
    with pytest.raises(TimeoutError), attempt(tmp_path, "libero", settings) as first:
        raise TimeoutError("fixture")
    parent = first.parent
    (parent / "handoff-2.approved").write_text(hashfile(first / "receipts.json"))
    with attempt(tmp_path, "libero", settings) as second:
        pass
    marker = parent / "handoff-3.approved"
    marker.write_text(hashfile(first / "receipts.json"))
    assert handoff_limit(parent) == 2
    digest = hashfile(second / "receipts.json")
    marker.write_text(digest)
    assert handoff_limit(parent) == 3
    current = dict(settings, supervision_version=2, monitor="active", jev="active")
    for key in ("monitor", "jev"):
        with (
            pytest.raises(ValueError, match="validation"),
            attempt(tmp_path, "libero", dict(current, **{key: "off"})),
        ):
            pytest.fail("inactive checks cannot use the validation ticket")
    assert not (parent / "handoff-3").exists()
    with pytest.raises(TimeoutError), attempt(tmp_path, "libero", current) as third:
        raise TimeoutError("fixture")
    assert third == parent / "handoff-3"
    result = inspect_take(third)
    assert result["attempt"] == 3 and result["validation_of"] == digest
    assert not result["success"] and hashfile(second / "receipts.json") == digest
    with pytest.raises(RuntimeError, match="spent"), attempt(tmp_path, "libero", current):
        pytest.fail("validation ran twice")

    retry = parent / "handoff-4.approved"
    retry.write_text(digest)
    assert handoff_limit(parent) == 3
    sealed = hashfile(third / "receipts.json")
    retry.write_text(sealed)
    assert handoff_limit(parent) == 4
    with pytest.raises(ValueError, match="semantic"), attempt(tmp_path, "libero", current):
        pytest.fail("old controller cannot spend the new validation")
    current = dict(current, supervision_version=3, semantic="active")
    with (
        pytest.raises(ValueError, match="validation"),
        attempt(tmp_path, "libero", dict(current, jev="shadow")),
    ):
        pytest.fail("inactive arbitration cannot spend a retry")
    assert not (parent / "handoff-4").exists()
    with pytest.raises(TimeoutError), attempt(tmp_path, "libero", current) as fourth:
        raise TimeoutError("fixture")
    result = inspect_take(fourth)
    assert result["attempt"] == 4 and result["revalidation_of"] == sealed
    assert result["validation_of"] == digest and not result["success"]
    (parent / "handoff-5.approved").write_text(hashfile(fourth / "receipts.json"))
    assert handoff_limit(parent) == 4
    with pytest.raises(RuntimeError, match="spent"), attempt(tmp_path, "libero", current):
        pytest.fail("retry ran twice")
    assert hashfile(third / "receipts.json") == sealed
    extra = dict(
        current,
        uncapped=True,
        planner_limit=None,
        review_limit=None,
        repair_limit=None,
        reply_limit=None,
        reply_model=LUNA,
        result_authority="astra",
    )
    marker = parent / "handoff-5.approved"
    marker.write_text(f"handoff-5 uncapped {sealed}")
    assert handoff_limit(parent) == 4
    fourth_hash = hashfile(fourth / "receipts.json")
    marker.write_text(f"handoff-5 uncapped {fourth_hash}")
    assert handoff_limit(parent) == 5
    with pytest.raises(ValueError, match="Uncapped"), attempt(tmp_path, "libero", current):
        pytest.fail("Implicit continuation")
    with pytest.raises(TimeoutError), attempt(tmp_path, "libero", extra) as fifth:
        raise TimeoutError("fixture")
    assert inspect_take(fifth)["continuation_of"] == fourth_hash
    with pytest.raises(RuntimeError, match="spent"), attempt(tmp_path, "libero", extra):
        pytest.fail("Reused continuation")
    sixth = parent / "handoff-6.approved"
    sixth.write_text(marker.read_text())
    assert handoff_limit(parent) == 5
    sixth.write_text(f"handoff-6 uncapped {hashfile(fifth / 'receipts.json')}")
    assert handoff_limit(parent) == 6
    with pytest.raises(TimeoutError), attempt(tmp_path, "libero", extra) as final:
        raise TimeoutError("fixture")
    assert inspect_take(final)["attempt"] == 6


def test_unsafe_inflight_carry_brakes_without_forgetting_contact():
    s = session()
    load_juice(s)
    s.last = action(515, 236, 250, 100, True)
    original = s.hand.state
    user(s, CLIPS[2])
    assert not s.driving and s.hand.state is original and s.env.drive == 0
    assert any(e["event"] == "interrupt" for e in s.events)
    assert not s._admitted(action(690, 72, 200, 0))
    assert s._admitted(action(690, 72, 200, 0, version=2))
    s.waiting = False
    s.hand.sample(8, (600, 150, 240), 53, 0, s.last, "橙汁")
    # A safe alternative destination is a model decision, not an origin constraint.
    assert s._admitted(action(430, 92, 240, 0, version=2))
    assert not s._admitted(action(430, 92, 240, 100, True, version=2))
    s.hand.sample(9, (430, 92, 114), 53, 0, s.last, "橙汁")
    assert s._admitted(action(430, 92, 114, 100, True, version=2))


def test_new_grasp_waits_for_evidence_and_corrected_surface():
    s = session()
    lifting_close = action(690, 72, 240, 0, True)
    assert not s._admitted(lifting_close) and not s._previewable(lifting_close)
    s.displaced_from = (618, -220)
    assert not s._previewable(action(618, -220, 113, 100, True))
    assert s._admitted(action(554, -220, 113, 100, True))
    assert not s._admitted(action(554, -220, 113, 0, True))
    close = action(690, 72, 113, 0, True)
    s.hand.sample(1, (690, 72, 113), 52, 0, close, "橙汁")
    assert s.hand.state.contact == "closing"
    assert s.hand.state.grasp is None
    assert s.hand.state.transition("new") == "closing"
    assert not s._admitted(action(690, 72, 240, 0))
    assert not s._admitted(action(554, -220, 200, 0))


@pytest.mark.parametrize("drive,gap", [(0, 10), (40, 32)])
def test_contact_loss_during_transition_is_not_a_goal_conflict(drive, gap):
    s = session()
    load_juice(s)
    user(s, CLIPS[2])
    p = s.hand.sample(8, (690, 72, 180), gap, drive, s.last, "牛奶")
    assert p.transition("牛奶") == "prior_load"
    p = s.hand.sample(9, (690, 72, 180), gap, drive, s.last, "牛奶")
    assert p.transition("牛奶") == "verify_loss" and p.grasp.item == "橙汁"
    assert not s._admitted(action(690, 72, 210, 0))


@pytest.mark.parametrize("gap", [69.9, 60, 72])
def test_withdrawal_survives_jaw_jitter_and_task_changes(gap):
    s = session()
    load_juice(s)
    hand = s.hand
    hand.sample(8, (690, 72, 113), 53, 0, s.last, s.target)
    opening = action(690, 72, 113, 100, True)
    hand.sample(9, (690, 72, 113), 72, 100, opening, s.target)
    assert hand.state.contact == "withdraw"
    hand.sample(10, (690, 72, 113), gap, 100, None, "")
    s.driving = False
    user(s, CLIPS[2])
    hand.sample(11, (690, 72, 113), 80, 100, None, "")
    assert hand.state.contact == "withdraw" and hand.state.last_release.item != s.target
    assert hand.blocked(action(565, 72, 113, 100))
    assert not hand.blocked(action(690, 72, 205, 100))
    hand.sample(12, (690, 72, 205), 80, 100, None, "")
    assert hand.state.contact == "free" and not hand.blocked(action(565, 72, 205, 100))


@pytest.mark.parametrize("opening", [True, False])
def test_short_segments_cannot_accumulate_a_low_sweep(opening):
    s = session()
    load_juice(s)
    hand = s.hand
    # Large horizontal transit at height remains a planner decision.
    assert not hand.blocked(action(530, 82, 220, 0))
    hand.sample(8, (530, 82, 220), 53, 0, s.last, s.target)
    hand.sample(9, (530, 82, 115), 53, 0, s.last, s.target)
    grip = 100 if opening else 0
    gap = 80 if opening else 53
    hand.sample(10, (530, 82, 115), gap, grip, action(530, 82, 115, grip, True), s.target)
    a = action(542, 82, 115, grip)
    assert not hand.blocked(a)
    hand.sample(11, (542, 82, 115), gap, grip, a, s.target)
    s._transition()
    assert hand.blocked(action(554, 82, 115, grip))
    assert not hand.blocked(action(542, 82, 220, grip))


def test_transition_rejects_goal_alert_but_rechecks_a_slip():
    s = session()
    load_juice(s)
    user(s, CLIPS[2])
    s.waiting = False
    s.last = action(690, 72, 113, 0, True, version=2, seq=33)
    original = s.hand.state
    w = replace(window(s), change=None)
    assert w.purpose == "transition"
    stamp = time.monotonic_ns()
    report = Report(1, w, stamp, stamp, "SHIFT")
    assert report.reject_reason(w.key, -1, stamp) == "wrong_verdict"
    s.monitor = NS(
        poll=lambda: replace(report, verdict="SLIP"), continue_if_current=lambda *args: None
    )
    s._review()
    assert not s.invalid and s.driving and not s.frozen
    assert s.supervision.followup is not None
    assert s.hand.state is original and s.version == 2 and not s.repairs


def test_transition_score_requires_actual_grasp_and_stable_return():
    from streamrua.shared.libero.audit import JUICE, MILK

    geoms = {"pads": [1, 2], "gripper": [1, 2, 3], "props": {JUICE: [4], MILK: [5, 6]}, "table": 7}
    grasp = {"item": "橙汁", "action": [1, 2, 0]}
    finals = [
        {"step": 0},
        {"step": 1, "physical": {"grasp": grasp}},
        {"step": 2, "transition": "prior_load", "physical": {"grasp": grasp}},
    ]
    events = [
        {"event": "contact", "step": 3, "physical": {"contact": "free", "last_release": grasp}}
    ]
    states = []
    for held in [False, True, True, False, False]:
        obj = {
            "pos": [0, 0, 0.08 if held else 0.04],
            "left_pad": held,
            "right_pad": held,
            "touching": [1, 2] if held else [7],
        }
        state = {"audit": {"objects": {JUICE: obj}}, "substeps": [{"pairs": []}]}
        states.append({"state": state})

    def score():
        step, checks = _transfer(states, finals, events, geoms)
        assert step == 3
        return checks

    assert all(score().values())
    finals[1]["physical"]["grasp"] = dict(grasp, action=[1, 3, 0])
    assert not score()["valid_transition"]
    finals[1]["physical"]["grasp"] = grasp
    obj["pos"][0] = 0.03
    assert not score()["returned_to_table"]
    obj["pos"][0] = 0
    obj["touching"].append(3)
    assert not score()["returned_to_table"]
    states[2]["state"]["audit"]["objects"][JUICE]["left_pad"] = False
    assert not score()["held_during_edit"]
    states[1]["state"]["substeps"][0]["pairs"] = [[1, 5], [6, 2]]
    assert not score()["valid_transition"]
    events[0]["physical"]["last_release"] = {"item": "牛奶"}
    assert _transfer(states, finals, events, geoms)[0] is None


def test_tts_error_leaves_caption_and_no_success(tmp_path):
    def fail(text):
        raise TimeoutError("synth timeout")

    with (
        closing(Log(tmp_path)) as log,
        closing(Speaker(tmp_path, log, NS(speak=fail), "record")) as speaker,
    ):
        speaker.say("要改拿牛奶吗？", turn_id=1, version=1, step=1, kind="clarify")
    [a] = _answers(tmp_path, rows(tmp_path / "events.jsonl"), [{"final_ns": 1}])
    assert a["error"] == "synth timeout" and a["caption"] == "要改拿牛奶吗？"
    assert not a["sent_to_speaker"] and not a["samples"]
    assert speaker.last_playback["error"] and not speaker.last_playback["samples"]


@pytest.mark.skipif(os.getenv("V05_HANDOFF_AUDIO") != "1", reason="opt-in local Zipformer and VITS")
@pytest.mark.parametrize("early", [False, True])
def test_offline_audio_loop(tmp_path, early):
    from streamrua.bench.recorder import hashfile
    from streamrua.v05.hearing import Listener
    from streamrua.v05.libero.handoff.audit import (
        _arbitrations,
        _recovery_chain,
        _reply_chain,
        _voice,
    )
    from streamrua.v05.libero.handoff.speech import fixtures
    from streamrua.v05.model import Inference
    from streamrua.v05.runtime.jev import Arbiter
    from streamrua.v05.runtime.speech import Synth

    local = os.getenv("V05_HANDOFF_JEV") == "1"

    from streamrua.v05.runtime.dialogue import Dialogue, grounded, opportunity

    gate = opportunity if local else lambda _: ("SILENT", {"SILENT": 1.0, "OFFER": 0.0})

    class AudioReply:
        def __call__(self, number, prompt, cancel):
            data = json.loads(prompt)
            if data["event"] == "listening":
                assert set(data) == {"event", "physical", "confirmed"}
            if data["event"] == "listening" or data["facts"].get("intent") == "progress":
                # Same artificial latency with and without advance synthesis.
                # Local ASR, Jev and audio continue on their own clocks.
                cancel.wait(1.7)
                return json.dumps(
                    {"speak": True, "text": "夹爪现在夹着东西。", "evidence": ["physical"]}
                )
            if data["confirmed"]:
                return json.dumps(
                    {
                        "speak": True,
                        "text": "牛奶已经放进篮子里了。",
                        "evidence": ["facts", "physical"],
                    }
                )
            return json.dumps({"speak": False})

        def close(self):
            pass

    with (
        closing(Synth()) as synth,
        closing(Log(tmp_path)) as log,
        closing(Speaker(tmp_path, log, synth, "record")) as speaker,
        closing(Listener(tmp_path)) as mic,
        closing(Inference(tmp_path, Planner)) as model,
        closing(
            Dialogue(
                AudioReply,
                verify=grounded if local else lambda *_: True,
                gate=gate if early else None,
            )
        ) as dialogue,
        closing(Monitor(tmp_path, Reviewer())) as monitor,
        closing(Arbiter("active")) if local else nullcontext() as arbiter,
    ):
        clips = fixtures(tmp_path, synth)
        assert not synth.can_say("夹爪开度为80毫米。")
        assert synth.can_say("夹爪开度为八十毫米。")
        s = Handoff(
            tmp_path,
            "libero",
            Hand(),
            model,
            mic,
            log,
            View(),
            clips=clips,
            speaker=speaker,
            dialogue=dialogue,
            monitor=monitor,
            arbiter=arbiter or RecordedIntents(),
            mode="active",
            commit="line",
        )
        s.loop()
    events = rows(tmp_path / "events.jsonl")
    finals = _voice(tmp_path, events, {"voices": [hashfile(p) for p in clips]})
    assert [e["text"] for e in finals] == list(CLIPS)
    answers = _answers(tmp_path, events, finals)
    assert answers[-1]["kind"] == "result" and answers[-1]["samples"] > 0
    assert all(not a["error"] and not a["sent_to_speaker"] for a in answers)
    for a in answers[:-1]:
        assert a["kind"] == "speech" and a["turn_id"] == 2
        assert a["samples"] > 0 or a["cancelled"]
    report = _reply_chain(events, 6, gate="jev" if early else "off")
    assert report["accepted"] == len(answers)
    if early:
        assert report["bound"] == 1 and any(e.get("contact_only") for e in events)
        assert len(answers) == 2 and answers[0]["samples"] > 0
        assert answers[0]["first_voiced_ms_after_final"] > 0
        assert answers[0]["first_voiced_ms_after_final"] < 1100
        print("Recorded question response", answers[0])
    else:
        assert not any(a["turn_id"] == 2 and a["samples"] for a in answers)
    if local:
        speech = next(e for e in events if e["event"] == "reply_request" and e["turn_id"] == 2)
        assert not grounded(speech["prompt"], "我已经把它放进去了。")
    summary = _arbitrations(events, "active")
    recovery = _recovery_chain(events, rows(tmp_path / "states.jsonl"), "active")
    assert recovery["confirmed"] and recovery["incidents"][0]["status"] == "grip_restored"
    assert summary["requested"] == len(CLIPS)
    if local:
        print("Local arbitration during audio replay", summary["delivered"])
        assert not summary["unconsumed"] and not any(a["error"] for a in summary["delivered"])


def replay_session(
    tmp_path,
    monkeypatch,
    planner,
    reviewer,
    *,
    arm=None,
    camera=None,
    voice=None,
    commit="line",
    arbiter=None,
    watch=None,
    mode="active",
    stop=None,
):
    """Exercise the real inference lanes, control loop and evidence writer on feedback doubles."""
    from streamrua.v05.libero.handoff import runtime
    from streamrua.v05.model import Inference

    monkeypatch.setattr(runtime, "EDIT_DELAY_NS", 0)
    with (
        closing(Log(tmp_path)) as log,
        closing(Inference(tmp_path, planner)) as model,
        closing(Monitor(tmp_path, reviewer, limits=limits(False))) as monitor,
    ):
        s = Handoff(
            tmp_path,
            "libero",
            arm or Hand(),
            model,
            Inputs(),
            log,
            camera or View(),
            clips=CLIPS,
            speaker=voice or Captions(),
            monitor=monitor,
            mode=mode,
            commit=commit,
            arbiter=arbiter or RecordedIntents(),
            watch=watch,
        )
        s.period = 2_500_000
        if stop:
            with pytest.raises(RuntimeError, match=stop):
                s.loop()
        else:
            s.loop()
    from streamrua.v05.libero.handoff.audit import _recovery_chain, _review_chain

    events, states = rows(tmp_path / "events.jsonl"), rows(tmp_path / "states.jsonl")
    _recovery_chain(events, states, mode, continuous=True)
    _review_chain(tmp_path, events, review_frames(tmp_path), states, mode)
    return s, events, states


@pytest.mark.parametrize("commit", ["line", "turn"])
def test_astra_can_correct_a_premature_end_with_the_load_still_held(tmp_path, monkeypatch, commit):
    class Premature(Planner):
        def stream(self, prompt, image, cancel):
            data = planner_state(prompt)
            if data.get("request") in ("candidate", "repair", "recheck"):
                yield program(
                    (554, -220, 200, 100),
                    (554, -220, 113, 100, True),
                    (554, -220, 113, 0, True),
                    (554, -220, 240, 0),
                    stop="END",
                )
            elif data.get("request") == "confirm" and data["physical"]["grasp"]:
                assert data["physical"]["contact"] == "carrying"
                assert data["physical"]["last_release"]["item"] == "橙汁"
                assert "OFFLINE_ONLY" not in prompt
                yield program(
                    (515, 236, 245, 0),
                    (515, 236, 130, 0, True),
                    (515, 236, 130, 100, True),
                    (515, 236, 260, 100),
                    stop="END",
                )
            else:
                yield from super().stream(prompt, image, cancel)

    # Even a positive review cannot complete the task or prevent revision.
    s, events, _ = replay_session(tmp_path, monkeypatch, Premature, Reviewer(), commit=commit)
    first, last = [e for e in events if e["event"] == "astra_final_request"]
    assert first["physical"]["grasp"]["item"] == "牛奶"
    assert last["physical"]["last_release"] == first["physical"]["grasp"]
    assert any(
        e["event"] == "execution_outcome"
        and e["seq"] == first["seq"]
        and e["physical"]["contact"] == "withdraw"
        for e in events
    )
    assert last["exposures"][0] > first["step"]
    assert not s.hand.state.grasp and s.supervision.proof.seq == last["seq"]
    assert [e["seq"] for e in events if e["event"] == "result_confirmed"] == [last["seq"]]
    assert not any(e["event"] == "review" and e["step"] > first["step"] for e in events)


@pytest.mark.parametrize(
    "decision,verdict",
    [("KEEP", "NOT_PLACED"), ("REPLACE", "NOT_PLACED"), ("KEEP", "UNKNOWN"), ("KEEP", "timeout")],
)
def test_disputed_result_reobserves_and_requires_a_new_inspection(
    tmp_path, monkeypatch, decision, verdict
):
    from streamrua.v05.provenance import trace

    class Repair(Planner):
        def stream(self, prompt, image, cancel):
            if planner_state(prompt).get(
                "request"
            ) == "confirm" and "review_advisory" in planner_state(prompt):
                assert (
                    planner_state(prompt)["physical"]["last_release"]
                    and "OFFLINE_ONLY" not in prompt
                )
                assert (
                    len(planner_state(prompt)["exposures"]) == 2
                    and "Recently started" in prompt
                    and CLIPS[-1] in prompt
                )
                if decision == "KEEP":
                    yield "KEEP"
                else:
                    yield program(
                        (471, 162, 206, 100),
                        (471, 162, 116, 100, True),
                        (471, 162, 116, 0, True),
                        (471, 162, 220, 0),
                        (513, 235, 220, 0),
                        (513, 235, 133, 0, True),
                        (513, 235, 133, 100, True),
                        (513, 235, 251, 100),
                        stop="END",
                    )
            else:
                for text in super().stream(prompt, image, cancel):
                    if (
                        decision == "REPLACE"
                        and planner_state(prompt).get("request") == "candidate"
                    ):
                        # The original release occurs at a different location.
                        text = text.replace("515 236", "471 162")
                    yield text

    class Doubt(Reviewer):
        results = 0

        def review(self, number, prompt, image, cancel):
            if "NOT_PLACED" in prompt:
                self.results += 1
                if self.results == 1:
                    if verdict == "timeout":
                        raise TimeoutError("unavailable")
                    return verdict
                if self.results <= 2 + (verdict != "NOT_PLACED"):
                    return "NOT_PLACED"
            return super().review(number, prompt, image, cancel)

    s, events, states = replay_session(
        tmp_path, monkeypatch, Repair, Doubt(), commit="turn" if decision == "REPLACE" else "line"
    )
    finals = [e for e in events if e["event"] == "final"]
    assert [e["version"] for e in finals] == [1, 1, 2]
    trace(tmp_path, events, states, [finals[0], finals[-1]], parse)
    results = [e for e in events if e["event"] == "review" and e["purpose"] == "result"]
    challenged = verdict == "NOT_PLACED"
    assert len(results) == (2 if challenged else 1)
    if challenged:
        assert all(e["verdict"] == "NOT_PLACED" for e in results)
    assert all(a["step"] < b["exposures"][0] for a, b in pairwise(results))
    # Two reports from one reviewer can inform normal confirmation only.
    assert not any(e["event"] == "intervention" and e["step"] >= results[0]["step"] for e in events)
    rulings = [e for e in events if e["event"] == "astra_final_request"]
    assert len(rulings) == 1 + int(decision == "REPLACE")
    check = rulings[0]
    assert results[-1]["step"] < min(check["exposures"])
    if challenged:
        assert check["advisory"] == results[-1]["window_id"]
    [proof] = [e for e in events if e["event"] == "result_confirmed"]
    assert (
        proof["authority"] == "astra"
        and proof["seq"] == s.supervision.proof.seq == rulings[-1]["seq"]
    )
    assert any(
        e["event"] == "decision" and e["seq"] == proof["seq"] and e["mode"] == "KEEP"
        for e in events
    )
    assert not s.speaker.texts and s.supervision.proof
    assert s.requests <= PLANNER_LIMIT and s.monitor.count <= REVIEW_LIMIT
    steps = [r for r in states if not r["hold"] and r["seq"] == check["seq"]]
    assert bool(steps) == (decision == "REPLACE")
    if steps:
        assert steps[0]["step"] > check["step"] and steps[-1]["step"] < min(
            rulings[-1]["exposures"]
        )
        assert s.hand.state.last_release.action[1] == check["seq"]
    else:
        assert all(r["hold"] for r in states[results[0]["step"] + 1 :])
    assert [e["status"] for e in events if e["event"] == "incident_end"] == [
        "grip_restored",
    ]


@pytest.mark.parametrize("response", ["OBSERVE", "HOLD", "KEEP\nREPLACE"])
def test_no_completed_astra_decision_stops_without_claim_or_new_motion(
    tmp_path, monkeypatch, response
):
    class VerifyOnly(Planner):
        def stream(self, prompt, image, cancel):
            if planner_state(prompt).get(
                "request"
            ) == "confirm" and "review_advisory" in planner_state(prompt):
                yield from response.splitlines(keepends=True)
            else:
                yield from super().stream(prompt, image, cancel)

    class Uncertain(Reviewer):
        def review(self, n, prompt, image, cancel):
            if "NOT_PLACED" in prompt:
                return "NOT_PLACED"
            return super().review(n, prompt, image, cancel)

    s, events, states = replay_session(
        tmp_path, monkeypatch, VerifyOnly, Uncertain(), stop="Unresolved evidence"
    )
    assert s.frozen and not s.driving and not s.pending
    checks = [e for e in events if e["event"] == "astra_final_request"]
    assert len({c["advisory"] for c in checks}) == 1
    assert len(checks) == (3 if response == "OBSERVE" else 1)
    assert all(a["step"] < min(b["exposures"]) for a, b in pairwise(checks))
    assert not any(e["event"] == "result_confirmed" for e in events)
    assert s.monitor.count <= REVIEW_LIMIT and s.requests <= PLANNER_LIMIT
    assert not any(e["event"] == "settled" for e in events)
    assert all(r["hold"] for r in states[checks[0]["step"] + 1 :])
    assert not s.speaker.texts and not s.supervision.proof


@pytest.mark.skipif(
    not os.environ.get("V05_HANDOFF_REPLAY"), reason="requires archived camera evidence"
)
@pytest.mark.parametrize("name", ["handoff", "handoff-2", *[f"handoff-{n}" for n in range(5, 10)]])
def test_archived_shift_uses_only_exposed_depth_and_complete_commands(name):
    """Replay the prefix up to first proposed intervention. Never instantiate a simulator."""
    root = Path(os.environ["V05_HANDOFF_REPLAY"]) / name
    if not (root / "events.jsonl").is_file():
        pytest.skip("Requires the corresponding sealed exposures")
    timeline = rows(root / "events.jsonl")
    history = {}
    for path in sorted((root / "depth").glob("*.npz")):
        with np.load(path, allow_pickle=False) as record:
            observation = json.loads(str(record["evidence"]))
        history[observation["step"]] = observation
    s = session(mode="shadow")
    s.env.left = 0  # No simulated path estimate in this read-only replay.
    observations = iter(history.values())
    events = iter(timeline)
    frame, e = next(observations), next(events)
    queue = {}
    trigger = -1
    owner = None
    # Interleave the measured control clock and actual arrival times. Do
    # not replay future plans, labels, or any post-intervention observations.
    with (root / "states.jsonl").open() as source:
        for row in map(json.loads, source):
            s.env.step = row["step"]
            while e and e["ns"] <= row["end"]:
                if e["event"] == "dispatch" and e["kind"] == "speech":
                    s.baseline = tuple(
                        tuple(p[k] for k in ("x", "y", "dx", "dy", "high"))
                        for p in history[e["image_step"]]["patches"]
                    )
                if e["event"] == "line":
                    cmd = Action(
                        e["version"],
                        e["seq"],
                        e["index"],
                        e["line"],
                        parse(e["line"].removeprefix("GUARD ")),
                    )
                    queue[e["seq"], e["index"]] = cmd
                if e["event"] in ("start", "discard"):
                    cmd = queue.pop((e["seq"], e["index"]))
                    if e["event"] == "start":
                        s.last = cmd
                e = next(events, None)
            s.pending.clear()
            s.pending.extend(queue.values())
            s.driving = not (row["done"] or row["hold"])
            s.version = row["version"]
            if owner != s.owner():
                s._transition(sampled=True)
                owner = s.owner()
            while frame and frame["analysis_ns"][1] <= row["end"]:
                if frame["step"] >= s.since and s.last and s.driving and s.last.move.grip == 100:
                    points = tuple(
                        tuple(p[k] for k in ("x", "y", "dx", "dy", "high"))
                        for p in frame["patches"]
                    )
                    image = replace(s.camera.current, step=frame["step"], ns=frame["freeze_ns"][0])
                    view = Exposure(
                        image,
                        row["step"],
                        row["state"]["opening_mm"],
                        row["state"]["eef"][2] * 1000,
                        points,
                    )
                    s.views.append(view)
                    s.supervision._approach(view)
                    if any(event["event"] == "intervention" for event in s.events):
                        trigger = frame["step"]
                        change = s.supervision.change
                        break
                frame = next(observations, None)
            if trigger >= 0:
                break
    assert s.driving and not s.frozen and not s.repairs
    truth = next(e["step"] for e in timeline if e["event"] == "perturb")
    before = next(e["step"] for e in timeline if e["event"] == "freeze")
    assert truth < trigger <= before
    assert change[1][0] - change[0][0] == pytest.approx(-64, abs=4)


def archived_encoders(s, row):
    # Rebuild a contiguous contact history without reading any scored contacts.
    step = s.env.step = row["step"]
    reading = row["state"]
    s.env.pose[:3, 3] = reading["eef"]
    s.env.gap = reading["opening_mm"]
    s.env.drive = reading["ctrl"][-2] * 2500
    cmd = None
    if not row["hold"]:
        cmd = Action(
            row["owner"],
            row["seq"],
            row["index"],
            row["line"],
            parse(row["line"].removeprefix("GUARD ")),
        )
        if cmd != s.last:
            s.last = cmd
            s.memory.started(cmd)
        s.after = step
    s.hand.sample(
        step,
        np.array(reading["eef"]) * 1000,
        s.env.gap,
        s.env.drive,
        cmd,
        s.targets[cmd.version] if cmd else "",
    )


def archived_exposure(s, root, exposure):
    with np.load(root / f"depth/{exposure:06d}.npz", allow_pickle=False) as data:
        frame = json.loads(str(data["evidence"]))
    stamp = frame["freeze_ns"][0]
    s.camera.frame = NS(step=exposure, ns=stamp, patches=frame["patches"])
    s.camera.current = replace(
        s.camera.current,
        step=exposure,
        ns=stamp,
        sensors=frame["measurements"],
        rgb=frame["rgb"],
        ready=None,
    )


@pytest.mark.skipif(
    not (Path(os.getenv("V05_HANDOFF_REPLAY", "")) / "handoff-3/failed.json").is_file(),
    reason="requires the sealed failed validation",
)
def test_archived_dispute_keeps_last_request_until_independent_confirmation(monkeypatch):
    """Rebuild the observed hand state. Stop before making any model prediction."""
    from streamrua.v05.runtime import controller as runtime
    from streamrua.v05.runtime import recovery
    from streamrua.v05.runtime.parallel import ParallelJaw as PhysicalMemory

    root = Path(os.environ["V05_HANDOFF_REPLAY"]) / "handoff-3"
    limit = json.loads((root / "ticket.json").read_text())["settings"]["planner_limit"]
    from streamrua.v05.libero.handoff import runtime as experiment

    monkeypatch.setattr(experiment, "PLANNER_LIMIT", limit)
    events = rows(root / "events.jsonl")
    dispatch = [e for e in events if e["event"] == "dispatch"][-1]
    assert dispatch["seq"] == limit and dispatch["kind"] == "observe"
    doubt = next(e for e in events if e["event"] == "review" and e["purpose"] == "result")
    fresh = next(e for e in events if e["event"] == "recapture" and e["kind"] == "placement")
    record = json.loads((root / f"reviews/{doubt['window_id']:02d}/review.json").read_text())
    assert record["raw"] == doubt["verdict"] == "NOT_PLACED"
    s = session()
    s.hand = PhysicalMemory()
    s.targets = {1: "橙汁", 2: "牛奶"}  # Recorded fixture annotations.
    s.version = dispatch["version"]
    s.turn_id = s.count
    s.target = s.targets[s.version]
    s.memory.hear(
        s.version,
        next(e["text"] for e in events if e["event"] == "final" and e["version"] == s.version),
    )
    s.requests = dispatch["seq"] - 1
    s.current = replace(s.current, seq=s.requests, version=s.version, ended=True)
    s.terminal = (root / f"queries/{s.requests:04d}/raw.txt").read_text().splitlines()[-1]
    assert s.terminal == "OBSERVE"
    offered = []
    s.monitor = NS(
        job=None, count=doubt["window_id"] - 1, offer=lambda w: offered.append(w) or True
    )
    s.model = NS(submit=lambda **kw: pytest.fail("one archived doubt cannot spend a request"))
    monkeypatch.setattr(runtime, "now", lambda: clock)
    monkeypatch.setattr(recovery, "now", lambda: clock)
    cameras = iter((*doubt["exposures"], fresh["step"] + 1, fresh["step"] + 6))
    exposure = next(cameras)
    with (root / "states.jsonl").open() as source:
        for row in map(json.loads, source):
            archived_encoders(s, row)
            step, clock = row["step"], row["end"]
            if step == dispatch["step"]:
                s._request("observe")
                assert s.terminal == "VERIFY" and s.requests == limit - 1
                assert s.hand.state.last_release.item == s.target
            if exposure is not None and step == exposure + 2:
                archived_exposure(s, root, exposure)
                s.supervision.observe()
                exposure = next(cameras, None)
                if len(s.views) == 2:
                    s.supervision.after_tick()
                    assert offered[-1].split
            if step == doubt["step"]:
                # The camera continued updating while Luna considered the original pair.
                with np.load(root / f"depth/{step // 5 * 5:06d}.npz", allow_pickle=False) as data:
                    frame = json.loads(str(data["evidence"]))
                s.camera.frame = NS(step=frame["step"], ns=frame["freeze_ns"][0])
                s.monitor.poll = lambda: Report(
                    doubt["window_id"],
                    offered[0],
                    record["sent_ns"],
                    record["received_ns"],
                    record["raw"],
                )
                clock = doubt["ns"]
                s._review()
                assert not s.supervision.incident and not s.views and s.supervision.doubt
    assert s.requests == limit - 1 and not s.frozen and s.terminal == "VERIFY"
    assert [v.picture.step for v in s.views] == [1860, 1865]
    assert len(offered) == 2 and offered[1].recheck and offered[1].split
    assert offered[1].first.picture.step > doubt["step"]
    assert offered[1].physical.last_release == offered[0].physical.last_release
    assert not s.driving and not s.pending and not s.supervision.proof


@pytest.mark.parametrize("fault", ["empty", "lost"])
def test_measured_grip_failure_recaptures_and_regrasps(tmp_path, monkeypatch, fault):
    def source(measured):
        assert measured["contact"] == fault
        if fault == "empty":
            assert measured["grasp"] is None
            return measured["failed_grasp"]
        assert measured["failed_grasp"] is None
        return measured["grasp"]

    class Resistance(Hand):
        failed_once = False
        unloading = False

        def tick(self):
            done = super().tick()
            m = self.m
            missing = (fault == "empty" and m.z == 113) or (
                fault == "lost" and m.z > 200 and self.pose[2, 3] > 0.15
            )
            if self.shifted and not self.failed_once and m.grip == 0 and m.x == 554 and missing:
                self.unloading = True
            if self.unloading:
                self.gap = self.drive * 0.8
                if self.drive == 100:
                    self.failed_once = True
                    self.unloading = False
            return done

    class Regrasp(Planner):
        def stream(self, prompt, image, cancel):
            if planner_state(prompt).get("request") == "recover":
                assert source(planner_state(prompt)["physical"])["item"] == "牛奶"
                assert "GUARD" in prompt and "OFFLINE_ONLY" not in prompt
                x, y, z = planner_state(prompt)["physical"]["tcp_mm"]
                yield program(
                    (x, y, z, 100, True),
                    (x, y, 215, 100),
                    (554, -220, 113, 100, True),
                    (554, -220, 113, 0, True),
                    (554, -220, 240, 0),
                    (515, 236, 245, 0),
                    (515, 236, 130, 0, True),
                    (515, 236, 130, 100, True),
                    (515, 236, 260, 100),
                    stop="END",
                )
            else:
                yield from super().stream(prompt, image, cancel)

    s, events, states = replay_session(tmp_path, monkeypatch, Regrasp, Reviewer(), arm=Resistance())
    [event] = [e for e in events if e["event"] == "grip_interlock"]
    assert event["kind"] == fault and source(event["physical"])["item"] == "牛奶"
    [request] = [e for e in events if e["event"] == "recovery_request" and e["kind"] == fault]
    assert event["step"] < request["exposures"][0] < request["exposures"][1]
    first = next(r for r in states[event["step"] + 1 :] if not r["hold"])
    assert first["seq"] == request["seq"] and first["line"].startswith("GUARD ")
    assert parse(first["line"].removeprefix("GUARD ")).grip == 100
    opened = next(
        e
        for e in events
        if e["event"] == "contact"
        and e["step"] > event["step"]
        and e["physical"]["contact"] == "withdraw"
    )
    # A failed pick cannot erase the previous, independently measured release
    # or turn the empty opening into a fictitious second deposit.
    prior = event["physical"]["last_release"]
    assert prior["item"] == "橙汁" and prior["action"] != source(event["physical"])["action"]
    assert opened["physical"]["last_release"] == prior
    assert opened["physical"]["released_at_mm"] == event["physical"]["released_at_mm"]
    assert s.hand.state.last_release.action[1] == request["seq"]
    assert not s.speaker.texts and s.supervision.proof
    assert any(
        e["event"] == "incident_end" and e["kind"] == fault and e["status"] == "grip_restored"
        for e in events
    )


@pytest.mark.parametrize("weakening", [True, False])
def test_slip_review_needs_nonoverlapping_evidence_and_respects_pause(weakening):
    s = session()
    load_juice(s)
    user(s, CLIPS[2])
    s.waiting = False
    s.confirmed = None
    s.last = action(690, 72, 113, 0, True, version=2, seq=9)
    s._transition()
    original = s.hand.state
    reports = []
    s.monitor = NS(poll=lambda: reports.pop(0), pending=None)
    w = replace(window(s), change=None)
    t = time.monotonic_ns()
    first = Report(1, w, t, t, "SLIP")
    reports.append(first)
    s._review()
    assert s.driving and not s.frozen
    reports.append(first)
    s._review()
    assert s.events[-1]["drop"] == "duplicate_or_out_of_order" and s.driving
    assert s.supervision.risk.traces["slip"].streak == 1
    newer = window(s)
    newer = replace(
        newer,
        change=None,
        first=replace(newer.first, picture=replace(newer.first.picture, step=13)),
        last=replace(
            newer.last, gap_mm=72 if weakening else 80, picture=replace(newer.last.picture, step=18)
        ),
    )
    t = time.monotonic_ns()
    reports.append(Report(2, newer, t, t, "SLIP"))
    s._review()
    if not weakening:
        assert s.driving and not s.frozen and s.hand.state is original
        assert s.supervision.incident is None
        return
    assert not s.driving and s.frozen and s.hand.state is original
    assert s.supervision.incident.kind == "slip" and s.supervision.incident.window == 2
    user(s, "暂停")
    assert s.paused and s.supervision.incident is None
    assert s.hand.state is original and not s._admitted(action(690, 72, 200, 0))


@pytest.mark.parametrize(
    "text,edit",
    [("继续", "KEEP"), ("然后放到货架上", "APPEND"), ("改拿葡萄汁", "REPLACE"), ("先别放", "HOLD")],
)
@pytest.mark.parametrize("mode", ["active", "shadow", "off"])
def test_jev_permission_never_creates_a_motion(tmp_path, mode, text, edit):
    from streamrua.v05.libero.handoff.audit import _arbitrations
    from streamrua.v05.runtime.jev import Arbiter

    s = session()
    arm = s.hand.state
    old = action(690, 72, 113, 100, True)
    s.pending.append(old)

    def provider(c):
        assert c.hand is arm and "OFFLINE_ONLY" not in c.prompt()
        assert old.line in c.queued and old.line not in c.history
        return intent_packet(c, edit, "葡萄汁" if edit == "REPLACE" else None)

    with closing(Arbiter(mode, provider)) as arbiter:
        s.arbiter = arbiter
        user(s, text)
        assert not s._admitted(old)
        arbiter.job.result(timeout=2)
        s._arbitrate()
        if edit != "HOLD":
            s.model = NS(submit=lambda **kw: Request(seq=8, folder=tmp_path, **kw))
            s._request("speech")
    log = _arbitrations(s.events, mode)
    [result] = log["delivered"]
    assert result["choice"] == edit and not result["drop"]
    assert result["applied"] == (mode == "active")
    assert s.hand.state is arm and not s.env.started
    assert s.paused == (edit == "HOLD")
    if edit == "HOLD":
        assert not s.pending
        return
    assert list(s.pending) == [old]
    if mode != "active":
        assert s.waiting and not s.edit
        assert not s._admitted(old)
    if edit == "REPLACE":
        assert s.locked_suffix and not s._admitted(old)
        s._consume("REPLACE\nMOVE 50", False, 1)
        assert list(s.pending) == [old]
        s._consume("0 0 217 90 0 0 40 100\nEND", True, 2)
        assert len(s.pending) == 1 and s.pending[0].version == s.version
    elif edit == "KEEP":
        assert s._admitted(old) == (mode == "active")
        s._consume("KEEP", True, 1)
        assert list(s.pending) == [old] and s._admitted(old)
    else:
        assert s._admitted(old) == (mode == "active")
        assert not s._admitted(action(690, 72, 113, 0, True))
        s._consume("APPEND\nMOVE 540 42 222 90 0 0 40 100\nEND", True, 1)
        assert len(s.pending) == 2 and s.pending[0] == old and s.pending[1].seq == 8


def test_reply_off_needs_no_output_device_or_verbal_fallback():
    s = session()
    load_juice(s)
    s.speaker = None
    original = s.hand.state
    user(s, CLIPS[1])
    s._wait_feedback()
    s._conclusion(failed=True)
    assert s.driving and s.hand.state is original
    assert not any(e["event"] in ("reply_request", "caption", "playback") for e in s.events)


def test_conflicting_keep_cannot_relabel_contact_or_unlock_the_queue():
    from streamrua.v05.runtime.jev import decide

    s = session()
    load_juice(s)
    original = s.hand.state
    s.pending.append(action(455, 145, 222, 0))
    snapshots = []
    s.arbiter = NS(mode="active", offer=snapshots.append)
    user(s, "改拿茶盒")
    s.arbiter.poll = lambda: decide(snapshots[0], lambda c: intent_packet(c, "KEEP", "茶盒"))
    with pytest.raises(RuntimeError, match="inconsistent_keep"):
        s._arbitrate()
    assert s.paused and not s.driving and not s.pending and not s.env.started
    assert s.hand.state is original and s.env.drive == 0 and s.target == original.grasp.item
    assert s.supervision.unresolved and not s.requests


def test_slow_semantic_response_cannot_clear_pause_or_touch_a_new_owner():
    from streamrua.v05.runtime.jev import decide

    s = session()
    load_juice(s)
    original = s.hand.state
    sent = []
    s.arbiter = NS(mode="active", offer=sent.append)
    user(s, "继续")
    answer = decide(sent[0], lambda c: intent_packet(c, "KEEP"))
    user(s, "暂停")
    assert len(sent) == 1 and not s._admitted(action(690, 72, 180, 0))
    s.arbiter.poll = lambda: answer
    s._arbitrate()
    assert not s.edit and not s.pending and s.listening
    pause = decide(sent[1], lambda c: intent_packet(c, "HOLD"))
    # A delayed duplicate from the old owner is never a resume command.
    responses = iter([pause, answer])
    s.arbiter.poll = lambda: next(responses)
    s._arbitrate()
    s._arbitrate()
    assert s.paused and not s.driving and s.hand.state is original
    assert s.events[-1]["drop"] == "owner_changed" and not s.events[-1]["applied"]


@pytest.mark.parametrize("locked", [True, False])
def test_wait_feedback_is_rate_limited_and_cancelled_on_motion_or_barge_in(monkeypatch, locked):
    from streamrua.v05.runtime import controller as runtime

    s = session()
    if locked:
        s.waiting = True
        s.pending.append(action(690, 72, 113, 0, True))
    records = []
    opportunities = []
    s.dialogue = NS(offer=lambda _, reason, facts: opportunities.append((reason, facts)))
    s.speaker.cancel_status = lambda: records.append("cancel")
    stamp = 9_000_000_000
    monkeypatch.setattr(runtime, "now", lambda: stamp)
    s._wait_feedback()
    stamp += 900_000_000
    s._wait_feedback()
    assert not s.speaker.texts
    stamp += 150_000_000
    s._wait_feedback()
    stamp += 8_000_000_000
    s._wait_feedback()
    assert len(opportunities) == 1 and opportunities[0][0] == "wait" and not s.speaker.texts
    s.driving = True
    s._wait_feedback()
    assert records == ["cancel"]
    s.listening = 2
    s.driving = False
    stamp += 3_500_000_000
    s._wait_feedback()
    assert len(opportunities) == 1 and not s.speaker.texts


@pytest.mark.parametrize("choice", ["SILENT", "OFFER", "error", "stale"])
def test_jev_wait_dispatch_is_early_bounded_and_never_uses_a_turn_for_silence(monkeypatch, choice):
    from streamrua.v05.libero.handoff.audit import _reply_chain
    from streamrua.v05.runtime import controller as runtime
    from streamrua.v05.runtime import dialogue

    s = session()
    s.heard = [CLIPS[0]]
    s.event("final", turn_id=1, text=CLIPS[0])
    generated, checked = [], []
    stamp = time.monotonic_ns() - 5_000_000_000
    monkeypatch.setattr(runtime, "now", lambda: stamp)
    monkeypatch.setattr(dialogue, "now", lambda: stamp)

    def gate(prompt):
        checked.append(json.loads(prompt)["facts"])
        if choice == "error":
            raise TimeoutError
        yes = choice != "SILENT"
        return "OFFER" if yes else "SILENT", {"OFFER": float(yes), "SILENT": float(not yes)}

    def generate(n, prompt, cancel):
        generated.append(n)
        return '{"speak":false}'

    generate.close = lambda: None
    with closing(dialogue.Dialogue(lambda: generate, gate=gate)) as d:
        s.dialogue = d
        s._wait_feedback()
        stamp += 700_000_000
        s._wait_feedback()
        d.gating[1].result(timeout=1) if choice != "error" else d.gating[1].exception(timeout=1)
        assert not generated and not s.requests and not d.count
        if choice == "stale":
            s.driving = True
            s._wait_feedback()
        d.poll(s)
        if choice == "SILENT":
            # Changing reasons does not create many remote calls or restart
            # the clock for the same uninterrupted pause.
            for seq in range(2, 6):
                s.current.seq = seq
                stamp += 600_000_000
                s._wait_feedback()
            d.gating[1].result(timeout=1)
            d.poll(s)
            stamp += 1_000_000_000
            s._wait_feedback()
            assert not d.gating and len(checked) == 2
            assert checked[-1]["elapsed_ms"] == 3100
        assert not s.speaker.texts and not s.requests
        d.finish(s)
    assert generated == ([1] if choice == "OFFER" else [])
    # Use the same synthetic time axis for the log clock in this fixture.
    for e in s.events:
        if e["event"] in ("reply_gate", "reply_request"):
            e["ns"] = e["submitted_ns"] + 1
    report = _reply_chain(s.events, 6, gate="jev")
    assert report["requested"] == len(generated) and len(report["gates"]) == len(checked)
    if generated:
        with pytest.raises(ValueError, match="speech gate"):
            _reply_chain([x for x in s.events if x["event"] != "reply_gate"], 6, gate="jev")


def test_status_cancellation_does_not_truncate_an_unrelated_answer(tmp_path):
    ready, release = threading.Event(), threading.Event()

    def speak(text):
        ready.set()
        assert release.wait(2)
        return b"\x00\x20" * 320

    with (
        closing(Log(tmp_path)) as log,
        closing(Speaker(tmp_path, log, NS(speak=speak), "record")) as speaker,
    ):
        try:
            speaker.say("已收到", turn_id=1, version=1, step=1, kind="ack")
            assert ready.wait(2)
            speaker.say("我在核对", turn_id=1, version=1, step=2, kind="wait")
            speaker.cancel_status()
        finally:
            release.set()
    answers = _answers(tmp_path, rows(tmp_path / "events.jsonl"), [{"final_ns": 1}])
    assert answers[0]["samples"] == 320 and not answers[0]["cancelled"]
    assert answers[1]["cancelled"] and not answers[1]["samples"]


@pytest.mark.parametrize("new_x", [518, 618])
def test_relocated_during_review_revokes_draft_even_if_target_returns(tmp_path, monkeypatch, new_x):
    moved, seen = threading.Event(), threading.Event()

    class MovingView(View):
        def pump(self, env):
            super().pump(env)
            if moved.is_set():
                self.frame.patches[0]["x"] = new_x
                seen.set()

    class LateReviewer(Reviewer):
        def review(self, number, prompt, image, cancel):
            if "Anonymous depth surface" in prompt:
                moved.set()
                assert seen.wait(2)
            return super().review(number, prompt, image, cancel)

    class MovingPlanner(Planner):
        def stream(self, prompt, image, cancel):
            for line in super().stream(prompt, image, cancel):
                if planner_state(prompt).get("request") == "recheck":
                    line = line.replace("554", str(new_x))
                yield line

    s, events, _ = replay_session(
        tmp_path, monkeypatch, MovingPlanner, LateReviewer(), camera=MovingView()
    )
    [candidate, fresh] = [e for e in events if e["event"] == "recovery_request"]
    [report] = [e for e in events if e["event"] == "review" and e["purpose"] == "approach"]
    assert report["verdict"] == "SHIFT" and not report["drop"]
    assert candidate["purpose"] == "candidate" and fresh["purpose"] == "recheck"
    assert fresh["exposures"][0] > report["step"]
    assert candidate["incident_id"] == fresh["incident_id"]
    assert not any(
        e["event"] in ("decision", "line", "start") and e["seq"] == candidate["seq"] for e in events
    )
    assert any(e["event"] == "relocated" and e["current"][1][0] == new_x for e in events)
    assert not any(m.x == 554 for m in s.env.started)
    assert any(m.x == new_x and m.grip == 0 for m in s.env.started)
    assert s.supervision.proof and s.requests <= PLANNER_LIMIT


def test_stale_camera_interlocks_only_protected_lines_and_keeps_drive(monkeypatch):
    from streamrua.v05.runtime import controller as runtime

    s = session()
    close = action(690, 72, 113, 0, True)
    retreat = action(690, 72, 205, 100)
    s.pending.append(close)
    s.supervision.caution = (610, -215)
    assert s._admitted(close)
    s.supervision.caution = (690, 74)
    assert not s._admitted(close) and s._admitted(retreat)
    s.supervision.caution = None
    s.camera.frame.ns -= 1_000_000_000
    assert not s._previewable(close) and not s._admitted(close) and s._admitted(retreat)
    s._start()
    assert s.vision_wait and s.pending and not s.env.started and s.hand.state.drive == 100
    s.camera.pump(s.env)
    s._start()
    assert s.driving and s.vision_wait is None
    assert s.env.started == [close.move]
    assert [e["event"] for e in s.events[:2]] == ["await_view", "view_restored"]

    s = session()
    s.pending.append(close)
    s.camera.frame = None
    s._start()
    monkeypatch.setattr(runtime, "now", lambda: s.vision_wait + runtime.RECAPTURE_NS + 1)
    with pytest.raises(RuntimeError, match="no fresh evidence"):
        s._start()
    assert not s.env.started and s.frozen and not s.pending


def test_stale_final_review_requires_two_later_frames():
    s = session()
    w = replace(window(s), change=None, stage="result")
    t = time.monotonic_ns()
    report = Report(1, w, t, t, "PLACED")
    s.supervision.inspecting = True
    s.views.extend((w.first, w.last))
    s.env.step = 30
    s.monitor = NS(poll=lambda: report)
    s._review()
    assert s.events[-1]["drop"] == "camera_stale"
    assert not s.supervision.inspecting and not s.supervision.proof and s.reviewed_ns == -1
    assert not s.views and s.since > s.env.step
    assert (
        report.reject_reason(w.key, -1, t, previous_step=w.first.picture.step)
        == "duplicate_or_out_of_order"
    )


@pytest.mark.parametrize("speech", ["暂停", "改拿茶盒"])
def test_superseded_candidate_cannot_resume_after_late_confirmation(speech):
    from streamrua.v05.runtime.risk import Incident

    s = session()
    s.last = action(618, -220, 230, 100)
    w = window(s)
    s.current.kind = "candidate"
    s.frozen = True
    t = time.monotonic_ns()
    s.supervision.incident = Incident(
        1, s.version, "shift", t, phase="review", attempts=1, seq=s.current.seq, change=w.change
    )
    s._consume(program((554, -220, 200, 100)), True, t)
    assert s.draft and not s.pending
    s.monitor = NS(poll=lambda: Report(1, w, t, t, "SHIFT"), pending=None)
    physical = s.hand.state
    user(s, speech)
    s._review()
    assert s.events[-1]["drop"] == "owner_changed"
    assert not s.draft and not s.pending and not s.env.started and s.hand.state is physical
    assert s.supervision.incident is None and s.version == 2 and s.repairs == 0
    assert s.paused == (speech == "暂停")


def test_shift_recheck_can_start_while_an_unrelated_luna_request_is_draining(tmp_path):
    s = session()
    s.last = action(618, -220, 205, 100)
    s.memory.started(s.last)
    s.baseline = s._exposure().surfaces
    s.env.shifted = True
    s.monitor = NS(job=Future(), count=1, cancel=threading.Event())
    s.model = NS(submit=lambda **kw: Request(seq=2, folder=tmp_path, **kw))
    s.supervision._begin("shift", change=((618, -220), (554, -220)))
    assert s.monitor.cancel.is_set()
    for n in range(2):
        s.env.step += 5
        s.camera.pump(s.env)
        s.supervision.observe()
        assert s.requests == n
    assert not s.monitor.job.done() and s.current.kind == "recheck"
    assert not s.env.started and s.frozen
    assert s.displaced_from == (618, -220)
    assert s._blocked(action(618, -220, 113, 100, True))
    [req] = [e for e in s.events if e["event"] == "recovery_request"]
    assert req["window_id"] is None and req["exposures"] == [5, 10]


def test_stuck_approach_review_cannot_block_astra_or_release_a_draft(tmp_path):
    s = session()
    s.last = action(618, -220, 205, 100)
    s.memory.started(s.last)
    s.baseline = s._exposure().surfaces
    s.env.shifted = True
    windows = []

    def offer(w):
        windows.append(w)
        s.monitor.job = Future()
        return True

    s.monitor = NS(job=None, count=0, offer=offer, cancel=threading.Event())
    s.model = NS(submit=lambda **kw: Request(seq=s.requests + 1, folder=tmp_path, **kw))
    s.supervision._begin("shift", change=((618, -220), (554, -220)))

    def observe_pair():
        for _ in range(2):
            s.env.step += 5
            s.camera.pump(s.env)
            s.supervision.observe()

    observe_pair()
    assert len(windows) == 1 and s.current.kind == "candidate"
    candidate = s.current
    s._consume(program((554, -220, 200, 100)), False, time.monotonic_ns())
    assert s.draft and not s.pending
    s.supervision.incident.deadline_ns = 0
    s.supervision.after_tick()
    assert s.monitor.cancel.is_set() and candidate.cancel.is_set()
    assert not s.draft and not s.pending and s.frozen
    observe_pair()
    assert s.current.kind == "recheck" and s.current.seq != candidate.seq
    assert planner_state(s.current.prompt)["exposures"] == [15, 20]
    t = time.monotonic_ns()
    s.monitor.poll = lambda: Report(1, windows[0], t, t, "UNKNOWN", error="timeout")
    s._review()
    assert s.events[-1]["drop"] == "phase_changed"
    assert len(windows) == 1 and not s.pending
    s._consume(program((554, -220, 200, 100)), True, time.monotonic_ns())
    assert s.pending[0].seq == s.current.seq and not s.frozen


def test_change_of_control_owner_retires_old_reassessment_without_dropping_queue(tmp_path):
    s = session()
    s.last = action(618, -220, 205, 100)
    s.driving = True
    s.env.left = 10
    pending = action(554, -220, 200, 100)
    s.pending.append(pending)
    s.model = NS(submit=lambda **kw: Request(seq=s.requests + 1, folder=tmp_path, **kw))
    s.supervision._begin("semantic")
    for n in range(1, 5):
        s.env.step = n * 5
        s.camera.pump(s.env)
        s.supervision.observe()
        if n == 2:
            motion = s.current
            assert motion.kind == "recover"
            s.driving = False
            s._transition(sampled=True)
            assert motion.cancel.is_set() and s.frozen
    assert s.current.seq != motion.seq and s.current.kind == "recover"
    assert planner_state(s.current.prompt)["exposures"] == [15, 20]
    assert list(s.pending) == [pending] and not s.env.started and s.frozen
    s.current.text, s.current.ended = "KEEP", True
    s._consume("KEEP", True, time.monotonic_ns())
    assert list(s.pending) == [pending] and not s.frozen


def test_queued_recovery_cannot_start_on_a_new_goal():
    from streamrua.v05.runtime.risk import Incident

    s = session()
    s.current.kind = "recover"
    s.supervision.incident = Incident(
        1, s.version, "placement", time.monotonic_ns(), phase="planning", attempts=1, seq=1
    )
    s._consume(program((519, -107, 211, 100)), True, time.monotonic_ns())
    assert s.pending and s.supervision.incident.phase == "queued"
    user(s, "你拿到了吗")
    assert s.pending and s.supervision.incident.phase == "queued"
    user(s, "改拿茶盒")
    s._start()
    assert not s.env.started and not s.pending and s.current.cancel.is_set()
    assert s.supervision.incident is None and s.target == "茶盒"
    assert any(e["event"] == "discard" and e["seq"] == 1 for e in s.events)


def test_loss_during_edit_merges_into_one_new_speech_request(tmp_path):
    s = session()
    load_juice(s)
    s.env.step = 7
    original = s.hand.state.grasp
    s.listening = 2
    s.env.gap = 15
    for step in (8, 9):
        s.env.step = step
        s.hand.sample(step, (690, 72, 180), 15, 0, s.last, s.target)
    s.supervision.loss()
    assert s.frozen and not s.driving and s.hand.state.contact == "lost"
    s.camera.frame = None
    user(s, "现在改拿茶盒")
    s.model = NS(poll=list, submit=lambda **kw: Request(seq=2, folder=tmp_path, **kw))
    s.collect()
    assert s.confirmed and s.frozen and s.requests == 0
    for step in (10, 11):
        s.env.step = step
        s.camera.pump(s.env)
        s.supervision.observe()
        s.collect()
        assert s.requests == step - 10
    q = s.current
    assert q.kind == "speech" and q.version == 2 and not s.frozen and s.waiting
    assert planner_state(q.prompt)["physical"]["contact"] == "lost" and planner_state(q.prompt)[
        "exposures"
    ] == [10, 11]
    assert "茶盒" in q.prompt and original.item in q.prompt
    assert s.hand.state.grasp is original and not s.hand.state.last_release
    assert not s._admitted(action(490, 125, 222, 0))
    s._consume(program((690, 72, 180, 100, True)), True, time.monotonic_ns())
    s._start()
    assert s.driving and s.last.seq == q.seq and s.last.move.grip == 100


@pytest.mark.parametrize("multiple", [False, True])
def test_ambiguous_destinations_only_invalidate_the_old_contact(tmp_path, multiple):
    s = session()
    s.monitor = NS(job=None, count=0)
    s.last = action(600, -178, 230, 100)
    s.memory.started(s.last)
    s.pending.append(action(618, -220, 113, 100, True))
    s.model = NS(submit=lambda **kw: Request(seq=2, folder=tmp_path, **kw))
    if multiple:
        s.camera.frame.patches.append({"x": 440, "y": 175, "dx": 32, "dy": 32, "high": 76})
    s.baseline = s._exposure().surfaces
    s.env.shifted = True
    for n in range(1, 5):
        s.env.step += 5
        s.camera.pump(s.env)
        patch = (440, 120, 32, 32, 76) if multiple else (618, -150, 52, 53, 141)
        s.camera.frame.patches.append(dict(zip(("x", "y", "dx", "dy", "high"), patch)))
        s.supervision.observe()
        if n == 1:
            assert not s.frozen and not s._admitted(s.pending[0])
        if n < 4:
            assert not s.requests
    assert s.frozen and not s.pending and not s.env.started
    assert s.supervision.incident.kind == "departure" and s.current.kind == "recover"
    evidence = planner_state(s.current.prompt)
    assert evidence["incident"]["anonymous_displacement"] is None
    assert evidence["old_contact_interlock_mm"] == [618, -220]
    assert evidence["exposures"] == [15, 20]
    assert s._blocked(action(618, -220, 113, 100, True))
    assert not s._blocked(action(554, -220, 210, 100))


def test_occlusion_does_not_clear_or_add_risk_and_reappearance_releases_local_caution():
    s = session()
    s.baseline = ((617, -220, 52, 53, 141),)
    s.pending.append(action(617, -220, 119, 100, True))
    w = window(s)
    s.supervision._approach(w.first)
    first = s.supervision.risk.traces["shift"]
    assert first.level == "watch" and not s._previewable(s.pending[0])
    s.supervision._approach(replace(w.last, surfaces=()))
    assert s.supervision.risk.traces["shift"] is first and not s._admitted(s.pending[0])
    appeared = replace(
        w.last,
        picture=replace(w.last.picture, step=12, ns=time.monotonic_ns()),
        surfaces=s.baseline,
    )
    s.supervision._approach(appeared)
    assert s.supervision.risk.traces["shift"].value == 0 and s._admitted(s.pending[0])
    assert not s.frozen and not s.supervision.incident


@pytest.mark.parametrize("doubt", [0, 1, 2])
def test_post_release_observe_saves_last_request_for_disputed_result(tmp_path, monkeypatch, doubt):
    """Reproduce an OBSERVE at the penultimate request, without starting a simulator."""
    remaining = iter(range(PLANNER_LIMIT - 1, -1, -1))

    class LateRelease(Planner):
        def prepare_request(self, seq, previous):
            # Count transport calls across both independent inference lanes.
            self.remaining = next(remaining)

        def stream(self, prompt, image, cancel):
            assert "remaining" not in planner_state(prompt)
            assert "remaining request count" not in prompt
            if planner_state(prompt).get(
                "request"
            ) == "confirm" and "review_advisory" in planner_state(prompt):
                assert self.remaining == 0 and "NOT_PLACED" in prompt
                yield "KEEP"
                return
            # Consume ordinary observations until the last grasp block.
            if (
                (planner_state(prompt).get("physical", {}).get("last_release") or {}).get("item")
                == "橙汁"
                and planner_state(prompt).get("request") == "observe"
                and self.remaining != 2
            ):
                yield "OBSERVE"
                return
            for packet in super().stream(prompt, image, cancel):
                if planner_state(prompt).get("request") == "candidate":
                    assert self.remaining == 1
                    packet = packet.removesuffix("END") + "OBSERVE"
                yield packet

    class Inspect(Reviewer):
        results = 0

        def review(self, n, prompt, image, cancel):
            if "NOT_PLACED" in prompt:
                self.results += 1
                assert "牛奶" in prompt and "放进篮子里" in prompt and "橙汁" in prompt
                if self.results <= doubt:
                    return "NOT_PLACED"
            return super().review(n, prompt, image, cancel)

    s, events, states = replay_session(tmp_path, monkeypatch, LateRelease, Inspect())
    [pending] = [e for e in events if e["event"] == "result_pending"]
    assert pending["terminal"] == "VERIFY" and pending["planner_remaining"] == 1
    assert s.requests == PLANNER_LIMIT
    checks = [e for e in events if e["event"] == "review" and e["purpose"] == "result"]
    assert len(checks) == 1 + int(doubt > 0)
    [final] = [e for e in events if e["event"] == "astra_final_request"]
    assert final["seq"] == PLANNER_LIMIT and checks[-1]["step"] < min(final["exposures"])
    if doubt == 2:
        [repair] = [e for e in events if e["event"] == "dispatch" and e["seq"] == PLANNER_LIMIT]
        assert repair["kind"] == "confirm" and checks[1]["step"] < repair["image_step"]
        assert all(e["step"] < repair["step"] for e in checks)
    else:
        assert not any(e["event"] == "incident" and e["kind"] == "placement" for e in events)
    assert all(r["hold"] for r in states[pending["step"] + 1 :])
    assert s.supervision.proof and not s.speaker.texts


def test_last_observation_depends_on_scheduling_only_never_a_predicted_outcome(tmp_path):
    for case in ("carrying", "wrong_goal", "queue", "low", "pending_speech", "disabled"):
        s = session()
        load_juice(s)
        s.driving = False
        s.turn_id = s.count
        if case != "carrying":
            at = (515, 236, 140)
            s.hand.sample(8, at, 80, 100, action(*at, 100, True), s.target)
            z = 184 if case == "low" else 210
            s.last = action(515, 236, z, 100)
            s.hand.sample(9, (515, 236, z), 80, 100, s.last, s.target)
        if case == "wrong_goal":
            s.target = "面包"
        if case == "queue":
            s.pending.append(action(515, 236, 245, 100))
        s.waiting = case == "pending_speech"
        s.terminal = "OBSERVE"
        s.requests = PLANNER_LIMIT - 1
        s.current.ended = True
        s.monitor = None if case == "disabled" else NS()
        s.model = NS(submit=lambda **kw: Request(seq=PLANNER_LIMIT, folder=tmp_path, **kw))
        s._request("observe")
        if case in ("queue", "pending_speech", "disabled"):
            assert s.current.kind == "observe" and s.requests == PLANNER_LIMIT
            assert not any(e["event"] == "result_pending" for e in s.events)
        else:
            assert s.terminal == "VERIFY" and s.requests == PLANNER_LIMIT - 1
            assert not s.supervision.proof and not s.env.started


def test_result_evidence_does_not_rewrite_user_history():
    s = session()
    history = ("把面包放到最上层", "改拿茶盒", "再改成放在右边")
    w = replace(window(s), change=None, intent=history, target="茶盒")
    assert str(history) in w.prompt() and "当前操作对象「茶盒」" in w.prompt()


def semantic_pair(s):
    """Advance only a fixture's measurement clock, preserving the executing line."""
    for _ in range(2):
        s.env.step += 5
        s.camera.pump(s.env)
        s.views.append(s._exposure())
    s.watch.schedule(s)


@pytest.mark.parametrize(
    "a,b,mode,stops",
    [
        ("DEVIATION", "DEVIATION", "active", True),
        ("CONFLICT", "CONFLICT", "active", True),
        ("CONFLICT", "DEVIATION", "active", False),
        ("DEVIATION", "CONSISTENT", "active", False),
        ("DEVIATION", "UNKNOWN", "active", False),
        ("CONFLICT", "CONFLICT", "shadow", False),
        ("DEVIATION", "DEVIATION", "weak", False),
        ("DEVIATION", "DEVIATION", "stale", False),
        ("CONFLICT", "CONSISTENT", "return", False),
    ],
)
def test_two_independent_semantic_checks_before_replanning(tmp_path, a, b, mode, stops):
    from streamrua.v05.runtime.jev import MODEL, VISUAL_CHOICES
    from streamrua.v05.runtime.semantic import SemanticWatch

    class Local:
        model = MODEL

        def review(self, number, prompt, packet, cancel):
            assert number == 1 and "Actually started" in prompt
            assert "OFFLINE_ONLY" not in prompt
            score = 0.51 if mode == "weak" else 0.94
            self.scores = {name: score if name == b else (1 - score) / 3 for name in VISUAL_CHOICES}
            return b

        def close(self):
            pass

    seen = []

    def remote(n, prompt, image, cancel):
        seen.append(prompt)
        return a

    s = session()
    load_juice(s)
    if mode == "return":
        user(s, "换成酸奶")
        s.waiting, s.confirmed = False, None
    s.env.step = 7
    s.memory.started(s.last)
    s.env.left = 60  # Long enough for an initial remote patrol.
    s.current.ended = True
    s.arbiter = NS(mode="active", job=None)
    s.model = NS(submit=lambda **kw: Request(seq=42, folder=tmp_path, **kw))
    with (
        closing(
            Monitor(
                tmp_path,
                NS(review=remote, close=lambda: None, model=LUNA, metadata={"effort": EFFORT}),
            )
        ) as lunar,
        closing(Monitor(tmp_path, Local(), local=True)) as local,
    ):
        s.monitor = lunar
        s.watch = SemanticWatch("shadow" if mode == "shadow" else "active", local)
        original = s.hand.state
        semantic_pair(s)
        assert lunar.job.result(timeout=3).verdict == a
        s._review()
        assert not s.supervision.incident and s.driving and s.requests == 0
        assert "v1/32/1" in seen[0] and "Current phase: motion" in seen[0]
        assert s.hand.state is original and s.env.drive == 0
        if mode == "return":
            assert "prior_load" in seen[0] and "酸奶" in seen[0]
            assert s.watch.suspicion and not s.supervision.incident
        s.watch.schedule(s)
        assert not local.job, "a repeated exposure cannot corroborate a concern"
        s.watch.next_local = 0
        semantic_pair(s)
        assert local.job.result(timeout=3).verdict == b
        if mode == "stale":
            s._transition()
        s._review()
        assert s.hand.state is original and s.env.drive == 0
        assert bool(s.supervision.incident) == stops and s.driving
        assert not s.requests and not s.pending
        assert [e["provider"] for e in s.events if e["event"] == "semantic_request"] == [
            "luna",
            "jev",
        ]
        if not stops:
            assert not any(e["event"] == "intervention" for e in s.events)
            return
        [confirm] = [e for e in s.events if e["event"] == "intervention"]
        assert confirm["kind"] == "semantic" and confirm["windows"] == [["luna", 1], ["jev", 1]]
        assert s.frozen and not s.views
        for j in range(2):
            s.env.step += 5
            s.camera.pump(s.env)
            s.supervision.observe()
            assert s.requests == j
        assert s.current.kind == "recover" and s.current.version == original.grasp.action[0]
        assert (
            planner_state(s.current.prompt)["incident"]["advisory"] == a
            and s.target in s.current.prompt
        )
        assert planner_state(s.current.prompt)["incident"]["kind"] == "semantic"
        assert s.hand.state == original and s.hand.state.grasp == original.grasp
        s._consume(program((690, 72, 234, 0)), True, time.monotonic_ns())
        s._start()
        assert (
            s.driving
            and s.last.seq == 42
            and s.env.drive == 0
            and s.hand.state.grasp == original.grasp
        )


def test_patrol_uses_remaining_motion_time_without_delaying_confirmation():
    from streamrua.v05.runtime import semantic

    s = session()
    load_juice(s)
    s.env.step = 7
    s.env.left = 5
    s.memory.started(s.last)
    s.arbiter = NS(mode="active", job=None)
    offered = []

    def accept(window):
        offered.append(window)
        return True

    local = NS(count=1, job=None, offer=accept)
    s.monitor = NS(count=1, job=None, offer=accept)
    watch = s.watch = semantic.SemanticWatch("active", local)
    original = s.hand.state
    semantic_pair(s)
    assert s.events[-1]["provider"] == "jev"
    first = watch.deferred_since
    assert first and not watch._patrol(s, first + 1)
    assert watch._patrol(s, first + semantic.MAX_AGE_NS)
    assert watch.outstanding == ("jev", 1)
    when = time.monotonic_ns()
    vote = Report(1, offered[-1], when, when, "DEVIATION", scores=(("DEVIATION", 0.98),))
    watch.receive(s, "jev", vote, "")
    semantic_pair(s)
    assert s.events[-1]["provider"] == "luna" and s.events[-1]["trigger"] == "confirm"
    assert watch.outstanding == ("luna", 1)
    sent = time.monotonic_ns()
    watch.receive(
        s, "luna", Report(1, offered[-1], sent, sent + 2_000_000_000, "CONFLICT"), "owner_changed"
    )
    assert list(watch.remote_times) == [2_000_000_000]
    assert not watch.suspicion and not s.supervision.incident
    s.env.left = 36
    assert not watch._patrol(s, first + 10)
    s.env.left = 48
    assert watch._patrol(s, first + 10)
    s.driving = False
    s.pending.append(action(480, 210, 210, 0))
    assert not watch._patrol(s, first + 10)
    s.pending.clear()
    s._transition()
    semantic_pair(s)
    assert s.events[-1]["provider"] == "luna" and s.events[-1]["trigger"] == "periodic"
    assert watch.deferred_since is None
    assert not s.frozen and not s.env.started and not s.requests and s.hand.state is original


def test_a_retired_luna_job_does_not_block_or_erase_the_next_local_observation(tmp_path):
    from streamrua.v05.libero.handoff.audit import _semantic_chain
    from streamrua.v05.runtime.jev import MODEL, VISUAL_CHOICES
    from streamrua.v05.runtime.semantic import SemanticWatch

    s = session()
    s.last, s.driving = action(460, 73, 245, 100), True
    s.env.left = 100
    s.memory.started(s.last)
    waiting, release = threading.Event(), threading.Event()

    def remote(n, prompt, packet, cancel):
        if n == 1:
            waiting.set()
            assert release.wait(3) and cancel.is_set()
            return "CONFLICT"
        assert not cancel.is_set()
        return "CONSISTENT"

    local = NS(
        model=MODEL,
        scores={k: float(k == "CONFLICT") for k in VISUAL_CHOICES},
        review=lambda *args: "CONFLICT",
        close=lambda: None,
    )
    with (
        closing(
            Monitor(
                tmp_path,
                NS(review=remote, close=lambda: None, model=LUNA, metadata={"effort": EFFORT}),
            )
        ) as lunar,
        closing(Monitor(tmp_path, local, local=True)) as witness,
    ):
        s.monitor = lunar
        s.watch = SemanticWatch("active", witness)
        semantic_pair(s)
        try:
            assert waiting.wait(2)
            s.last = action(520, 90, 245, 100, index=1)
            s.memory.started(s.last)
            s._transition()
            assert lunar.cancel.is_set() and s.watch.retired == {("luna", 1): "owner_changed"}
            s.watch.next_local = 0
            semantic_pair(s)
            witness.job.result(timeout=2)
            s._review()
            assert s.watch.suspicion[0] == "jev" and not lunar.job.done()
        finally:
            release.set()
        lunar.job.result(timeout=2)
        s._review()
        assert not s.watch.retired and s.watch.suspicion[0] == "jev"
        semantic_pair(s)
        assert lunar.job.result(timeout=2).verdict == "CONSISTENT"
        s._review()
        assert not s.watch.suspicion and not s.supervision.incident
        assert s.driving and not s.requests
    states = {}
    for req in (x for x in s.events if x["event"] == "semantic_request"):
        for n in req["exposures"]:
            states[n] = dict(req["key"], hold=False, done=False)
    config = {"monitor": "active", "jev": "active", "semantic": "active"}
    events = json.loads(json.dumps(s.events))
    report = _semantic_chain(tmp_path, events, review_frames(tmp_path), states, config)
    assert report["luna"] == 2 and report["jev"] == 1 and not report["unconsumed"]
    assert [v["drop"] for v in report["windows"]] == ["", "owner_changed", ""]
    bad = [e for e in events if e["event"] != "semantic_retired"]
    with pytest.raises(ValueError, match="semantic"):
        _semantic_chain(tmp_path, bad, review_frames(tmp_path), states, config)


@pytest.mark.parametrize("slow", ["luna", "jev"])
def test_expired_patrol_releases_the_other_worker_and_late_vote_is_ignored(slow):
    from streamrua.v05.runtime.semantic import MAX_AGE_NS, SemanticWatch

    s = session()
    s.last, s.driving = action(460, 73, 245, 100), True
    s.memory.started(s.last)
    s.env.left = 100 if slow == "luna" else 5
    windows = []

    def worker():
        w = NS(job=None, count=0, cancel=threading.Event())

        def accept(window):
            assert w.job is None
            w.count += 1
            w.job = Future()
            windows.append(window)
            return True

        w.offer = accept
        return w

    s.monitor = worker()
    s.watch = SemanticWatch("active", worker())
    semantic_pair(s)
    assert s.watch.outstanding == (slow, 1)
    assert s.watch.expires == windows[0].first.picture.ns + MAX_AGE_NS
    s.watch.expires = 0
    s.watch.next_local = 0
    s.env.left = 100
    semantic_pair(s)
    other = "jev" if slow == "luna" else "luna"
    assert s.watch.outstanding == (other, 1)
    assert s.watch.retired == {(slow, 1): "expired"}
    assert (s.monitor if slow == "luna" else s.watch.local).cancel.is_set()
    for source, window in ((other, windows[1]), (slow, windows[0])):
        stamp = time.monotonic_ns()
        s.watch.receive(
            s, source, Report(1, window, stamp, stamp, "CONFLICT", scores=(("CONFLICT", 1.0),)), ""
        )
    assert s.events[-1]["drop"] == "expired"
    assert s.watch.suspicion[0] == other and not s.watch.retired
    assert s.driving and not s.supervision.incident and not s.requests


def test_semantic_polling_without_alarms_is_bounded_and_never_blocks_the_hand(tmp_path):
    from streamrua.v05.runtime import semantic
    from streamrua.v05.runtime.jev import MODEL, VISUAL_CHOICES

    s = session()
    s.last, s.driving = action(460, 73, 245, 100), True
    s.memory.started(s.last)
    s.arbiter = NS(mode="active", job=None)
    pending = threading.Event()

    class Delayed:
        model = MODEL

        def __init__(self):
            self.scores = {k: float(k == "CONSISTENT") for k in VISUAL_CHOICES}

        def review(self, *args):
            assert pending.wait(3)
            return "CONSISTENT"

        def close(self):
            pass

    with closing(Monitor(tmp_path, Delayed(), local=True)) as observer:
        s.watch = semantic.SemanticWatch("active", observer)
        try:
            semantic_pair(s)
            assert observer.count == 1 and observer.poll() is None
            for _ in range(4):
                semantic_pair(s)
                assert observer.pending is None and observer.count == 1 and s.driving
        finally:
            pending.set()
        observer.job.result(timeout=3)
        s._review()
        assert s.events[-1]["verdict"] == "CONSISTENT" and not s.events[-1]["drop"]
        semantic_pair(s)
        assert observer.count == 1
        s.watch.next_local = 0
        s.arbiter.job = object()
        semantic_pair(s)
        assert observer.count == 1
        s.arbiter.job = None
        semantic_pair(s)
        assert observer.count == 2 and s.events[-1]["trigger"] == "periodic"
        observer.job.result(timeout=3)
        s._review()
        assert not s.requests and not s.supervision.incident and s.driving


@pytest.mark.parametrize("noise", ["clear", "isolated", "disagree", "wrong_target"])
def test_paired_semantic_execution_and_interference(tmp_path, monkeypatch, noise):
    """A wrong load can have normal jaw resistance. Only independent review spots the mixup."""
    from streamrua.v05.libero.handoff.audit import _semantic_chain
    from streamrua.v05.runtime.jev import MODEL, VISUAL_CHOICES
    from streamrua.v05.runtime.semantic import SemanticWatch

    wrong = noise == "wrong_target"

    class Route(Planner):
        def stream(self, prompt, image, cancel):
            if planner_state(prompt).get("request") == "recover":
                assert planner_state(prompt)["incident"]["advisory"] == "CONFLICT"
                yield program(
                    (690, 72, 200, 100),
                    (690, 72, 113, 100, True),
                    (690, 72, 113, 0, True),
                    (690, 72, 240, 0),
                )
                return
            for text in super().stream(prompt, image, cancel):
                if wrong and (
                    "New user instruction" in prompt
                    and planner_state(prompt).get("transition") != "prior_load"
                    or (planner_state(prompt).get("physical", {}).get("grasp") or {}).get(
                        "origin_mm", [None]
                    )[0]
                    == 606
                ):
                    text = text.replace("690 72", "606 72")
                yield text

    class LongApproach(Hand):
        def start(self, m):
            super().start(m)
            if m.y == 72 and m.z == 200 and m.grip == 100:
                self.left = 64

    class TwoLoads(View):
        def pump(self, env):
            super().pump(env)
            self.frame.patches.append({"x": 606, "y": 72, "dx": 52, "dy": 53, "high": 141})

    class Check(Reviewer):
        def review(self, n, prompt, image, cancel):
            if "Read-only execution check" in prompt:
                return "CONSISTENT" if noise == "clear" else "CONFLICT"
            return super().review(n, prompt, image, cancel)

    class Witness:
        model = MODEL

        def review(self, n, prompt, image, cancel):
            choice = "CONSISTENT"
            if n == 1 and wrong:
                choice = "CONFLICT"
            elif n == 1 and noise == "disagree":
                choice = "DEVIATION"
            self.scores = {k: float(k == choice) for k in VISUAL_CHOICES}
            return choice

        def close(self):
            pass

    results = []
    for enabled in (False, True):
        run = tmp_path / ("active" if enabled else "off")
        run.mkdir()
        arm = LongApproach()
        control = RecordedIntents()
        with closing(Monitor(run, Witness(), local=True)) if enabled else nullcontext() as local:
            s, events, states = replay_session(
                run,
                monkeypatch,
                Route,
                Check(),
                arm=arm,
                camera=TwoLoads(),
                arbiter=control,
                watch=SemanticWatch("active", local) if enabled else None,
            )
        config = {"monitor": "active", "jev": "active", "semantic": "active" if enabled else "off"}
        report = _semantic_chain(run, events, review_frames(run), states, config)
        actions = [(m.x, m.y, m.z, m.grip) for m in arm.started]
        pickup = next(m.x for m in arm.started if m.grip == 0)
        assert s.supervision.proof and not s.speaker.texts
        assert (pickup == 690) == (not wrong or enabled)
        assert len(report["interventions"]) == int(enabled and wrong)
        if enabled and wrong:
            repaired = [
                e for e in events if e["event"] == "incident_end" and e["kind"] == "semantic"
            ]
            assert repaired[0]["status"] == "execution_checked"
            modified = [
                dict(e, verdict="UNKNOWN")
                if e["event"] == "semantic_observation" and e["provider"] == "jev"
                else e
                for e in events
            ]
            with pytest.raises(ValueError, match="semantic"):
                _semantic_chain(run, modified, review_frames(run), states, config)
        results.append((actions, s.requests))
        print(
            "Pair",
            noise,
            config["semantic"],
            "pickup",
            pickup,
            "planner",
            s.requests,
            "extra stops",
            len(report["interventions"]),
            "steps",
            len(states) - 1,
        )
    if not wrong:
        assert results[0] == results[1]


@pytest.mark.parametrize("interrupt", [True, False])
def test_status_finishes_short_clause_only_until_the_user_speaks(tmp_path, interrupt):
    talking = threading.Event()
    history = []

    def log(tag, **kwargs):
        if tag == "tts_ready":
            talking.set()
        history.append((tag, kwargs))

    synth = NS(speak=lambda _: b"\x00\x20" * 3200)
    with closing(Speaker(tmp_path, NS(event=log), synth, "record")) as speaker:
        speaker.say("我在规划。", turn_id=1, version=1, step=1, kind="wait")
        assert talking.wait(2)
        assert speaker.busy
        if interrupt:
            speaker.cancel()
        else:
            speaker.cancel_status()
    output = history[-1][1]
    assert output["cancelled"] == interrupt
    assert (output["samples"] == 3200) != interrupt
    assert speaker.last_playback == {
        "output": "record",
        "samples": output["samples"],
        "cancelled": interrupt,
        "error": False,
    }


@pytest.mark.parametrize("fault", ["clear", "glitch", "occluded", "persistent", "settled"])
def test_open_jaws_do_not_authorize_dragging_a_load(tmp_path, monkeypatch, fault):
    """Stationary reinspection and a real queue transition, with encoder and camera doubles."""

    class ObservePads(View):
        samples = 0

        def pump(self, env):
            super().pump(env)
            if not (
                env.started
                and not env.left
                and env.gap >= 70
                and env.m.z == 113
                and env.m.x == 690
                and any(m.grip < 100 for m in env.started)
            ):
                return
            self.samples += 1
            if fault == "occluded" and self.samples <= 2:
                self.frame.patches.pop()
            elif (
                fault == "persistent"
                or fault == "glitch"
                and self.samples == 1
                or fault == "settled"
                and self.samples <= 2
            ):
                self.frame.patches[-1]["y"] = 60

    class Center(Planner):
        def stream(self, prompt, image, cancel):
            if (
                planner_state(prompt).get("request") == "recover"
                and planner_state(prompt)["pending_clearance"]
            ):
                assert planner_state(prompt)["clearance"]["xy"][1] == 60
                yield program((690, 60, 113, 100, True), (690, 60, 220, 100)).replace(
                    " 40 100", " 10 100"
                )
            elif planner_state(prompt).get("request") == "recover":
                yield program((690, 72, 220, 100))
            else:
                yield from super().stream(prompt, image, cancel)

    s, events, states = replay_session(
        tmp_path, monkeypatch, Center, Reviewer(), camera=ObservePads()
    )
    start = next(e for e in events if e["event"] == "release_check")
    end = next(e for e in events if e["event"] == "separated")
    started = [e for e in events if e["event"] == "start" and start["ns"] < e["ns"] < end["ns"]]
    actions = [
        e for e in events if e["event"] == "anomaly_arbitration" and e["kind"] == "separation"
    ]
    assert len(actions) == int(fault in ("persistent", "settled"))
    assert len(started) == int(fault == "persistent")
    if actions:
        assert actions[0]["streak"] >= 2 and actions[0]["choice"] == "HOLD"
        assert actions[0]["physical"]["last_release"]["item"] == "橙汁"
        assert any(e["event"] == "incident_end" and e["status"] == "withdrawn" for e in events)
    if started:
        assert started[0]["line"] == "GUARD MOVE 690 60 113 90 0 0 10 100"
    for row in states[start["step"] : end["step"] + 1]:
        assert row["state"]["opening_mm"] >= 70
        assert row["state"]["eef"][2] == pytest.approx(0.113)
    assert s.supervision.proof and not s.hand.separation


@pytest.mark.parametrize("name", ["handoff", *[f"handoff-{n}" for n in range(2, 10)]])
def test_archived_release_clearance_uses_only_visible_surfaces_and_hand(name):
    from streamrua.v05.runtime.parallel import ReleaseGuard
    from streamrua.v05.runtime.physical import Grasp, Physical

    folder = os.getenv("V05_HANDOFF_REPLAY")
    if not folder or not (Path(folder) / name / "states.jsonl").exists():
        pytest.skip("requires archived handoff feedback")
    root = Path(folder) / name
    events = rows(root / "events.jsonl")
    changes = [e for e in events if e["event"] == "contact"]
    release = next(e for e in changes if e["transition"] == "withdraw")
    opening = next(e for e in changes if e["physical"]["contact"] == "opening")
    hand = Physical(
        **(release["physical"] | {"last_release": Grasp(**release["physical"]["last_release"])})
    )
    frames = []
    for path in sorted((root / "depth").glob("*.npz")):
        if abs(int(path.stem) - hand.step) > 18:
            continue
        with np.load(path, allow_pickle=False) as d:
            f = json.loads(str(d["evidence"]))
        frames.append(
            NS(
                step=f["step"],
                ns=f["freeze_ns"][0],
                ready=f["analysis_ns"][1],
                patches=f["patches"],
            )
        )
    earlier = [f for f in frames if f.step < hand.step and f.ready <= release["ns"]]
    later = [f for f in frames if f.step > hand.step][:2]
    with open(root / "states.jsonl") as source:
        for row in map(json.loads, source):
            n = row["step"]
            if n == opening["step"] - 1:
                width = row["state"]["opening_mm"]
            if n == hand.step:
                guard = ReleaseGuard.arm(hand, earlier[-1], release["ns"], width=width)
                assert guard
            if n in [f.step for f in later]:
                state = row["state"]
                sample = replace(
                    hand,
                    step=n,
                    tcp_mm=tuple(x * 1000 for x in state["eef"]),
                    gap_mm=state["opening_mm"],
                )
                guard.sample(sample, np.array(state["orientation"])[:2, 1])
            if n >= later[-1].step:
                break
    a, b = (guard.observe(f, 1) for f in later)
    print(
        "Clearance",
        name,
        hand.step,
        a.step,
        round(a.margin, 3),
        b.step,
        round(b.margin, 3),
        guard.confirmed,
    )
    assert guard.confirmed
    if name == "handoff-4":
        assert a.tight and b.tight and a.offset * b.offset > 0
    else:
        assert a.clear and b.clear


@pytest.mark.parametrize("preview", [True, False])
def test_unverified_audio_is_never_queued_logged_or_written(tmp_path, preview):
    from streamrua.v05.runtime.dialogue import Dialogue, opportunity

    s = session()
    load_juice(s)
    s.heard = [CLIPS[0]]
    done = threading.Event()
    synth = NS(can_say=lambda _: True, speak=lambda _: done.set() or b"\0\x20" * 320)

    def propose(*args):
        return json.dumps({"speak": True, "text": "候选回答。", "evidence": ["physical"]})

    def reject(*args):
        assert done.wait(2) and not speaker.busy
        return False

    propose.close = lambda: None
    with (
        closing(Log(tmp_path)) as log,
        closing(Speaker(tmp_path, log, synth, "record")) as speaker,
        closing(Dialogue(lambda: propose, reject, gate=opportunity if preview else None)) as d,
    ):
        s.speaker, s.dialogue = speaker, d
        s.listening = 2
        d.listen(s)
        if preview:
            assert done.wait(2) and not speaker.busy
        else:
            assert not d.job
        s.mic.play(2, CLIPS[1])
        s.mic.ready = s.mic.ready[-1:]
        s.onset = s.mic.ready[0].onset
        s.inputs()
        s._arbitrate()
        d.finish(s)
        assert not speaker.jobs and s.events[-1]["drop"] == "unverified"
    assert not list((tmp_path / "answers").iterdir())
    assert not rows(tmp_path / "events.jsonl")


def test_only_live_verified_model_text_can_reach_captions(tmp_path):
    from streamrua.v05.libero.handoff.audit import _reply_chain
    from streamrua.v05.runtime.dialogue import Dialogue

    s = session()
    load_juice(s)
    s.env.step = 7
    s.heard = [CLIPS[0]]
    s.memory.started(s.last)
    s.pending.append(action(455, 145, 222, 0))
    s.event("final", turn_id=1, text=CLIPS[0])
    text = "此刻夹爪开度是五十三毫米。"
    checked = []

    def verify(prompt, utterance):
        data = json.loads(prompt)
        assert data["speech"] == s.heard and data["physical"]["grasp"]["action"] == [1, 32, 0]
        assert data["physical"]["gap_mm"] == 53 and not data["confirmed"]
        assert data["execution"]["started"] == [s.last.line]
        assert data["execution"]["queued_only"] == [s.pending[0].line]
        assert "OFFLINE_ONLY" not in prompt
        checked.append(utterance)
        return True

    def generate(n, prompt, cancel):
        assert n == 1 and not cancel.is_set()
        return json.dumps({"speak": True, "text": text, "evidence": ["physical"]})

    generate.close = lambda: None
    with (
        closing(Log(tmp_path)) as log,
        closing(
            Speaker(
                tmp_path, log, NS(speak=lambda _: b"\0" * 320, can_say=lambda _: True), "record"
            )
        ) as speaker,
        closing(Dialogue(lambda: generate, verify)) as dialogue,
    ):
        s.speaker = speaker
        s.dialogue = dialogue
        before = s.owner(), s.hand.state, tuple(s.pending)
        s._feedback("speech", intent="progress", edit="KEEP")
        dialogue.job.result(timeout=2)
        assert not speaker.jobs
        dialogue.poll(s)
        assert before == (s.owner(), s.hand.state, tuple(s.pending)) and s.requests == 0
        assert checked == [text]
    captions = [e for e in rows(tmp_path / "events.jsonl") if e["event"] == "caption"]
    assert [c["text"] for c in captions] == [text]
    result = _reply_chain(s.events + captions, 6)
    assert result == {"requested": 1, "accepted": 1, "dropped": {}, "pending": None}
    for bad in ([dict(captions[0], text="unattributed")], captions * 2):
        with pytest.raises(ValueError, match="Caption"):
            _reply_chain(s.events + bad, 6)
    with pytest.raises(ValueError, match="Caption"):
        _reply_chain(captions, 0)


@pytest.mark.parametrize(
    "fault",
    [
        "silent",
        "malformed",
        "empty",
        "unsupported",
        "unattributed",
        "provider",
        "verifier",
        "next_turn",
        "next_owner",
        "new_contact",
        "barge_in",
        "expired",
        "wait_ended",
        "unpronounceable",
    ],
)
def test_dialogue_fails_silent_without_touching_control(monkeypatch, fault):
    from streamrua.v05.runtime import dialogue

    s = session()
    load_juice(s)
    stamp = time.monotonic_ns()
    monkeypatch.setattr(dialogue, "now", lambda: stamp)
    s.wait_key = ("plan", 1)

    class Model:
        def __call__(self, n, prompt, cancel):
            if fault == "provider":
                raise TimeoutError()
            if fault == "silent":
                return '{"speak":false}'
            if fault == "malformed":
                return "KEEP\nMOVE 0"
            return json.dumps(
                {
                    "speak": True,
                    "text": " " if fault == "empty" else "test",
                    "evidence": ["missing" if fault == "unattributed" else "physical"],
                }
            )

        def close(self):
            pass

    def check(*_):
        if fault == "verifier":
            raise TimeoutError()
        return fault != "unsupported"

    with closing(dialogue.Dialogue(Model, check)) as d:
        s.dialogue = d
        s._feedback("wait", wait=s.wait_key)
        d.job.result(timeout=1)
        if fault == "next_turn":
            s.turn_id += 1
        elif fault == "next_owner":
            s._transition()
        elif fault == "new_contact":
            s.hand.state = replace(s.hand.state, contact="lost")
        elif fault == "barge_in":
            d.cancel()
        elif fault == "expired":
            stamp += dialogue.TTL_NS + 1
        elif fault == "wait_ended":
            s.wait_key = None
        elif fault == "unpronounceable":
            s.speaker.can_say = lambda _: False
        d.poll(s)
        assert not s.speaker.texts and not s.env.started and s.driving and not s.requests
        [event] = [e for e in s.events if e["event"] == "reply_result"]
        assert event["drop"] and not event["verified"] and not event["text"]


@pytest.mark.parametrize("dependent", [False, True])
def test_verified_turn_claim_survives_motion_but_never_a_new_turn(dependent):
    from streamrua.v05.libero.handoff.audit import _reply_chain
    from streamrua.v05.runtime.dialogue import Dialogue

    s = session()
    s.heard = [CLIPS[0]]
    s.event("final", turn_id=1, text=CLIPS[0])
    cancellations = []
    captured = []
    s.speaker.cancel = lambda: cancellations.append(s.turn_id)

    def speak(text, **fields):
        s.speaker.busy = True
        evidence = {k: fields[k] for k in ("execution", "physical", "generation")}
        s.event(
            "caption", kind=fields["kind"], turn_id=fields["turn_id"], text=text, evidence=evidence
        )

    s.speaker.say = speak

    def generate(*args):
        return json.dumps(
            {
                "speak": True,
                "text": "夹爪已张开。" if dependent else "你说的是橙汁。",
                "evidence": ["physical"]
                if dependent
                else ["speech", "intent", "facts", "confirmed"],
            }
        )

    generate.close = lambda: None
    with closing(
        Dialogue(lambda: generate, lambda p, _: captured.append(json.loads(p)) or True)
    ) as d:
        s.dialogue = d
        s._feedback("speech", intent="task", edit="REPLACE")
        d.job.result(timeout=1)
        s._transition()
        d.poll(s)
        assert ("physical" in captured[0]) is dependent
        assert ("execution" in captured[0]) is dependent
        if dependent:
            assert s.events[-1]["drop"] == "stale" and not d.speaking
            return
        assert _reply_chain(s.events, 6)["accepted"] == 1
        assert d.speaking and not cancellations
        s._transition()
        d.poll(s)
        assert d.speaking and not cancellations
        s.turn_id += 1
        d.poll(s)
        assert not d.speaking and cancellations == [2]
        changed = [
            dict(e, evidence=["physical"]) if e["event"] == "reply_result" else e for e in s.events
        ]
        with pytest.raises(ValueError, match="Unverified"):
            _reply_chain(changed, 6)


@pytest.mark.parametrize("interrupt", ["motion", "new_contact", "new_turn"])
def test_dialogue_and_player_share_the_wait_cancellation_policy(tmp_path, interrupt):
    from streamrua.v05.runtime.dialogue import Dialogue

    s = session()
    history = []
    talking = threading.Event()

    def log(tag, **fields):
        history.append((tag, fields))
        if tag == "tts_ready":
            talking.set()

    def generate(*_):
        return json.dumps({"speak": True, "text": "我在核对。", "evidence": ["execution"]})

    generate.close = lambda: None
    synth = NS(speak=lambda _: b"\x00\x20" * 4000, can_say=lambda _: True)
    with (
        closing(Speaker(tmp_path, NS(event=log), synth, "record")) as speaker,
        closing(Dialogue(lambda: generate, lambda *_: True)) as d,
    ):
        s.dialogue, s.speaker = d, speaker
        s.wait_key = ("plan", 1)
        s._feedback("wait", wait=s.wait_key)
        d.job.result(timeout=2)
        d.poll(s)
        assert talking.wait(1)
        s.driving = True
        s._transition()
        s._wait_feedback()
        d.poll(s)
        if interrupt == "new_contact":
            s.hand.state = replace(s.hand.state, contact="lost")
        if interrupt == "new_turn":
            s.listening = 2
        d.poll(s)
    tag, out = history[-1]
    assert tag == "playback"
    assert out["cancelled"] == (interrupt != "motion")
    assert out["completed_clauses"] == int(interrupt == "motion")


@pytest.mark.parametrize(
    "case",
    [
        "valid",
        "edit",
        "pause",
        "lost",
        "relabeled",
        "unrelated",
        "unsupported",
        "silent",
        "question_after_silence",
        "question_after_rejection",
        "superseded_silence",
        "expired",
        "long_question",
        "late_verification",
    ],
)
def test_contact_draft_waits_for_a_real_question_and_rechecks_live_evidence(case, monkeypatch):
    from streamrua.v05.libero.handoff.audit import _reply_chain
    from streamrua.v05.runtime import dialogue

    s = session()
    load_juice(s)
    s.env.step = 7
    s.heard = [CLIPS[0]]
    s.event("final", turn_id=1, text=CLIPS[0])
    checked, generations = [], []
    prepared = threading.Event()
    stamp = time.monotonic_ns()
    monkeypatch.setattr(dialogue, "now", lambda: stamp)
    s.log.event = lambda tag, **kw: s.events.append(dict(event=tag, ns=stamp, **kw))

    class Provider:
        def __call__(self, n, prompt, cancel):
            data = json.loads(prompt)
            generations.append(data)
            if data["event"] != "listening":
                if case in ("question_after_silence", "question_after_rejection"):
                    assert data["speech"][-1] == CLIPS[1]
                    return json.dumps(
                        {"speak": True, "text": "手里夹着东西。", "evidence": ["physical"]}
                    )
                return '{"speak":false}'
            assert set(data) == {"physical", "event", "confirmed"}
            assert set(data["physical"]) == {"grasp_action", "contact", "drive"}
            prepared.set()
            if case in ("silent", "question_after_silence", "superseded_silence"):
                return '{"speak":false}'
            keys = ["execution"] if case == "unsupported" else ["physical"]
            return json.dumps({"speak": True, "text": "夹着东西。", "evidence": keys})

        def close(self):
            pass

    def verify(prompt, text):
        nonlocal stamp
        context = json.loads(prompt)
        checked.append(context)
        if case == "long_question":
            stamp += 1_000_000_000
        elif case == "late_verification":
            stamp += dialogue.TTL_NS + 1
        assert context["speech"][-1] == CLIPS[1]
        if case in ("question_after_silence", "question_after_rejection") and len(generations) == 2:
            assert context == generations[1]
            assert context["physical"]["grasp"]["action"] == [1, 32, 0]
            assert context["facts"]["intent"] == "progress"
            return True
        assert context["contact_only"] and not context["confirmed"]
        assert context["physical"] == generations[0]["physical"]
        assert "execution" not in context and "intent" not in context
        return case not in ("unrelated", "question_after_rejection")

    def say(text, **fields):
        s.speaker.texts.append(text)
        s.event(
            "caption",
            kind=fields["kind"],
            turn_id=fields["turn_id"],
            text=text,
            evidence={k: fields[k] for k in ("execution", "physical", "generation")},
        )

    s.speaker.say = say
    with closing(dialogue.Dialogue(Provider, verify, gate=dialogue.opportunity)) as d:
        s.dialogue = d
        text = {"edit": CLIPS[2], "pause": "先别放"}.get(case, CLIPS[1])
        s.listening = 2
        s.mic.play(2, text)
        *prior, packet = s.mic.ready
        s.mic.ready = prior
        s.inputs()
        assert prepared.wait(timeout=2)
        d.poll(s)
        assert not checked and not s.speaker.texts
        s.mic.ready = [packet]
        s.inputs()
        d.poll(s)
        assert not checked and not s.speaker.texts
        if case == "expired":
            stamp += dialogue.TTL_NS + 1
        elif case in ("long_question", "late_verification"):
            stamp += dialogue.TTL_NS - 300_000_000
        s._arbitrate()
        if case in ("lost", "superseded_silence"):
            s.hand.state = replace(s.hand.state, contact="lost")
        if case == "relabeled":
            # The same action number does not authenticate a different load.
            s.hand.state = replace(s.hand.state, grasp=replace(s.hand.state.grasp, item="水杯"))
        s._transition()
        d.finish(s)
    answered = case in ("valid", "question_after_silence", "question_after_rejection", "long_question")
    assert bool(s.speaker.texts) == answered
    assert s.requests == 0 and not s.env.started
    assert s.hand.state.grasp.item == ("水杯" if case == "relabeled" else "橙汁")
    events = json.loads(json.dumps(s.events))
    report = _reply_chain(events, 6, gate="jev")
    assert report["accepted"] == int(answered)
    if case in ("silent", "question_after_silence"):
        assert [g["event"] for g in generations] == ["listening", "speech"]
        assert generations[1]["speech"] == list(CLIPS[:2])
        assert report["requested"] == 2 and report["bound"] == 1
        assert report["dropped"] == {"silent": 2 - int(answered)}
    if case in ("unrelated", "question_after_rejection"):
        assert [g["event"] for g in generations] == ["listening", "speech"]
        assert report["dropped"]["unverified"] == 1
        assert "夹着东西。" not in s.speaker.texts
        assert "夹着东西。" not in json.dumps(generations[1], ensure_ascii=False)
    if case in ("superseded_silence", "unsupported"):
        assert len(generations) == 1
    if case == "valid":
        assert checked and len(generations) == 1
        assert report["bound"] == 1
        assert s.events[-1]["event"] == "caption"
        req = next(e for e in events if e["event"] == "reply_request")
        assert json.loads(req["model_prompt"]) == generations[0]
        sent = req["model_prompt"]
        req["model_prompt"] = req["prompt"]
        with pytest.raises(ValueError, match="contact draft"):
            _reply_chain(events, 6, gate="jev")
        req["model_prompt"] = sent
        events[-1]["evidence"]["physical"]["grasp"]["item"] = "水杯"
        with pytest.raises(ValueError, match="Caption"):
            _reply_chain(events, 6, gate="jev")


def test_real_question_after_silent_draft_obeys_barge_in_and_final_reserve():
    from streamrua.v05.libero.handoff import REPLY_LIMIT as LIMIT
    from streamrua.v05.runtime.dialogue import Dialogue, opportunity

    s = session()
    load_juice(s)
    s.heard = [CLIPS[0]]
    waiting = threading.Event()
    calls = []

    def generate(number, prompt, cancel):
        data = json.loads(prompt)
        calls.append(data["event"])
        if data["event"] == "speech":
            assert data["speech"][-1] == CLIPS[1]
            waiting.set()
            assert cancel.wait(2)
            return json.dumps({"speak": True, "text": "还夹着。", "evidence": ["physical"]})
        return '{"speak":false}'

    generate.close = lambda: None
    with closing(
        Dialogue(lambda: generate, lambda *_: True, gate=opportunity, limits=limits(False))
    ) as d:
        d.count = LIMIT - 3
        s.dialogue = d
        user(s, CLIPS[1])
        d.job.result(timeout=2)
        d.poll(s)
        assert waiting.wait(2) and d.count == LIMIT - 1
        user(s, CLIPS[2])
        d.finish(s)
        assert not s.speaker.texts and s.hand.state.grasp.item == "橙汁"
        assert s.events[-1]["drop"] == "stale"
        s._feedback("result", confirmed=False)
        d.finish(s)
        assert d.count == LIMIT and calls == ["listening", "speech", "result"]


@pytest.mark.parametrize("verdict", ["DIRECT", "UNRELATED", "UNCLEAR"])
def test_ordinary_answer_must_address_the_actual_question(monkeypatch, verdict):
    from streamrua.v05.runtime import dialogue

    calls = []

    def ask(state, questions):
        calls.append(state)
        assert set(questions) == {"support", "answers"}
        return {
            key: {
                "decision": choice,
                "probabilities": {k: float(k == choice) for k in questions[key]["criteria"]},
            }
            for key, choice in [("support", "SUPPORTED"), ("answers", verdict)]
        }

    monkeypatch.setattr(dialogue, "_ask", ask)
    prompt = json.dumps(
        {"event": "speech", "speech": ["现在什么进度？"], "facts": {"intent": "progress"}}
    )
    assert dialogue.grounded(prompt, "候选回答。") == (verdict == "DIRECT")
    assert len(calls) == 1


def test_handoff_presents_the_guard_prefix_in_every_motion_request():
    from streamrua.v05.libero.motion import SYNTAX

    s = session()
    for reason in ("speech", "next", "repair", "observe", "confirm"):
        prompt = s._prompt(s.camera.current, reason=reason, restored=False)
        assert f"GUARD {SYNTAX}" in prompt
        assert "GUARD MOVE 6" not in prompt


@pytest.mark.parametrize(
    "confirmed,elapsed,accepted", [(False, 5, False), (True, 5, True), (True, 9, False)]
)
def test_only_an_astra_result_can_have_a_longer_audio_deadline(
    monkeypatch, confirmed, elapsed, accepted
):
    from dataclasses import asdict

    from streamrua.v05.libero.handoff.audit import _reply_chain
    from streamrua.v05.runtime import dialogue

    s = session()
    s.heard = [CLIPS[0]]
    s.event("final", turn_id=1, text=CLIPS[0])
    if confirmed:
        s.event("astra_final_request", seq=9, exposures=[10, 15])
        s.event(
            "result_confirmed", authority="astra", seq=9, key=asdict(s.owner()), target=s.target
        )
        s.event("settled")
    start = time.monotonic_ns()
    stamp = start
    monkeypatch.setattr(dialogue, "now", lambda: stamp)

    def say(text, **fields):
        evidence = {k: fields[k] for k in ("execution", "physical", "generation")}
        s.event(
            "caption", kind=fields["kind"], turn_id=fields["turn_id"], text=text, evidence=evidence
        )

    s.speaker.say = say

    def generate(*args):
        return json.dumps({"speak": True, "text": "夹爪已张开。", "evidence": ["physical"]})

    generate.close = lambda: None
    with closing(dialogue.Dialogue(lambda: generate, lambda *_: True)) as d:
        s.dialogue = d
        s._feedback(
            "result",
            confirmed=confirmed,
            seq=9 if confirmed else None,
            authority="astra" if confirmed else None,
            adjudication={
                "verdict": "KEEP",
                "exposures": [10, 15],
                "instructions": s.heard,
                "item": s.target,
            }
            if confirmed
            else None,
        )
        d.job.result(timeout=1)
        stamp += elapsed * 1_000_000_000
        d.finish(s)
    for e in s.events:
        if e["event"] in ("reply_result", "caption"):
            e["ns"] = stamp
    assert _reply_chain(s.events, 6)["accepted"] == int(accepted)
    [req] = [e for e in s.events if e["event"] == "reply_request"]
    data = json.loads(req["prompt"])
    if confirmed:
        wrong = dict(data["facts"]["adjudication"], exposures=[1, 2])
        altered = dict(data, facts=dict(data["facts"], adjudication=wrong))
        with pytest.raises(ValueError, match="adjudication"):
            _reply_chain(
                [dict(e, prompt=json.dumps(altered)) if e is req else e for e in s.events], 6
            )
    fake = dict(data, last_completed="Never played")
    with pytest.raises(ValueError, match="Unplayed"):
        _reply_chain([dict(e, prompt=json.dumps(fake)) if e is req else e for e in s.events], 6)
    req["ttl_ns"] += 1
    with pytest.raises(ValueError, match="Unaffiliated"):
        _reply_chain(s.events, 6)


@pytest.mark.parametrize("vote", ["UPDATE", "REPEAT", "UNCLEAR"])
def test_wait_grounding_checks_new_information_in_one_model_request(monkeypatch, vote):
    from streamrua.v05.runtime import dialogue

    s = session()
    s.dialogue = NS(previous="之前的回答。", completed="")
    s.speaker.last_playback = {"samples": 100, "cancelled": False, "error": False}
    data = json.loads(dialogue._snapshot(s, "wait", {}).prompt)
    assert data["last_completed"] == s.dialogue.previous
    s.dialogue.previous = "未完成的回答。"
    s.speaker.last_playback["cancelled"] = True
    item = dialogue._snapshot(s, "wait", {})
    assert json.loads(item.prompt)["last_completed"] == data["last_completed"]
    calls = []

    def ask(state, questions):
        calls.append(state)
        assert questions.keys() == {"support", "relevance"}
        return {
            key: {
                "decision": choice,
                "probabilities": {k: float(k == choice) for k in questions[key]["criteria"]},
            }
            for key, choice in [("support", "SUPPORTED"), ("relevance", vote)]
        }

    monkeypatch.setattr(dialogue, "_ask", ask)
    assert dialogue.grounded(item.prompt, "候选回答。") == (vote == "UPDATE")
    assert len(calls) == 1


@pytest.mark.parametrize("change", ["motion", "contact", "user", "identity"])
def test_grip_only_voice_survives_motion_but_not_new_evidence(change):
    from streamrua.v05.runtime.dialogue import Dialogue

    s = session()
    load_juice(s)
    s.heard = [CLIPS[0]]
    verified = []

    def generate(n, prompt, cancel):
        assert json.loads(prompt)["grip"]["contact"] == "carrying"
        return json.dumps({"speak": True, "text": "还握着。", "evidence": ["grip"]})

    def verify(prompt, text):
        data = json.loads(prompt)
        assert data["grip_only"] and not data["confirmed"]
        assert set(data["physical"]) == {"contact", "drive", "grasp_action"}
        assert not {"execution", "observations", "intent"} & data.keys()
        verified.append(text)
        return True

    generate.close = lambda: None
    with closing(Dialogue(lambda: generate, verify)) as d:
        s.dialogue = d
        d.offer(s, "speech", {"intent": "task"})
        d.job.result(timeout=2)
        s.driving = False
        if change == "contact":
            s.hand.state = replace(s.hand.state, contact="lost")
        if change == "user":
            s.listening = 2
        if change == "identity":
            s.hand.state = replace(s.hand.state, grasp=replace(s.hand.state.grasp, item="新物体"))
        d.poll(s)
        assert verified == ["还握着。"]
        assert bool(s.speaker.texts) == (change == "motion")


def test_unpronounceable_grip_answer_does_not_repeat_with_unlimited_calls():
    from streamrua.v05.runtime.dialogue import Dialogue

    s = session()
    load_juice(s)
    s.heard = [CLIPS[0], CLIPS[1]]
    s.speaker.can_say = lambda text: False

    def generate(n, prompt, cancel):
        return json.dumps({"speak": True, "text": "还握着。", "evidence": ["grip"]})

    generate.close = lambda: None
    with closing(Dialogue(lambda: generate, lambda *_: True)) as d:
        s.dialogue = d
        d.offer(s, "speech", {"intent": "progress"})
        d.job.result(timeout=2)
        d.poll(s)
        assert d.count == 1 and d.job is d.pending is None
        assert s.events[-1]["drop"] == "unpronounceable"
        assert not s.speaker.texts


@pytest.mark.parametrize("vote", ["CURRENT", "STALE", "UNCLEAR"])
@pytest.mark.parametrize("last", [None, "此前的话。"])
@pytest.mark.parametrize("relevance", ["UPDATE", "REPEAT", "UNCLEAR"])
def test_confirmed_reply_requires_temporal_as_well_as_factual_support(
    monkeypatch, vote, last, relevance
):
    from streamrua.v05.runtime import dialogue

    def ask(state, questions):
        answers = {"support": "SUPPORTED", "timing": vote, "relevance": relevance}
        assert questions.keys() == answers.keys()
        return {
            key: {
                "decision": choice,
                "probabilities": {k: float(k == choice) for k in questions[key]["criteria"]},
            }
            for key, choice in answers.items()
        }

    monkeypatch.setattr(dialogue, "_ask", ask)
    prompt = json.dumps(
        {"event": "result", "confirmed": True, "last_completed": last}
    )
    assert dialogue.grounded(prompt, "候选回答。") == (
        vote == "CURRENT" and relevance == "UPDATE"
    )


@pytest.mark.skipif(
    os.getenv("V05_HANDOFF_JEV") != "1" or not os.getenv("V05_HANDOFF_REPLAY"),
    reason="requires local Jev and recorded dialogue",
)
def test_archived_speech_timing_and_repeated_wait():
    from streamrua.v05.runtime.dialogue import grounded

    base = Path(os.environ["V05_HANDOFF_REPLAY"])
    for take, reason in ((8, "wait"), (9, "result")):
        path = base / f"handoff-{take}" / "events.jsonl"
        if not path.is_file():
            pytest.skip("Requires sealed speech examples")
        events = rows(path)
        answer = next(e for e in events if e["event"] == "caption" and e["kind"] == reason)
        req = next(
            e
            for e in events
            if e["event"] == "reply_request" and e["number"] == answer["evidence"]["generation"]
        )
        data = json.loads(req["prompt"])
        if reason == "wait":
            assert data["playback"]["samples"] and not data["playback"]["cancelled"]
            data["last_completed"] = data["previous_caption"]
        assert not grounded(json.dumps(data, ensure_ascii=False), answer["text"])
        if reason == "result":
            assert data["confirmed"] and data["physical"]["gap_mm"] > 70
            # Factually true, but incidental to the user's requested outcome.
            assert not grounded(req["prompt"], "夹爪已张开。")
            assert grounded(req["prompt"], "牛奶已经放进篮子里了。")


def test_unlimited_requests_still_require_serialized_independent_evidence(tmp_path):
    from streamrua.v05.libero.handoff import REPLY_LIMIT as LIMIT
    from streamrua.v05.libero.handoff.audit import _reply_chain
    from streamrua.v05.runtime.dialogue import Dialogue

    s = session()
    s.heard = [CLIPS[0]]
    s.event("final", turn_id=1, text=CLIPS[0])

    def silent(*args):
        return '{"speak":false}'

    silent.close = lambda: None
    with closing(Dialogue(lambda: silent)) as d:
        s.dialogue = d
        for _ in range(LIMIT + 3):
            s._feedback("speech", intent="task")
            d.finish(s)
        assert d.count == LIMIT + 3 and not s.speaker.texts
    assert _reply_chain(s.events, None, uncapped=True)["requested"] == LIMIT + 3
    with pytest.raises(ValueError, match="overlapping"):
        _reply_chain(s.events, LIMIT)
    with closing(Monitor(tmp_path, Reviewer())) as reviewer:
        reviewer.count = REVIEW_LIMIT + 1
        assert reviewer.offer(window(s))
        assert reviewer.job.result(timeout=2).verdict == "SHIFT"


def test_slow_reply_never_blocks_or_backlogs_control():
    from streamrua.v05.libero.handoff import REPLY_LIMIT as LIMIT
    from streamrua.v05.runtime.dialogue import Dialogue

    s = session()
    busy = threading.Event()
    release = threading.Event()
    called = []

    class Slow:
        def __call__(self, n, prompt, cancel):
            called.append((n, json.loads(prompt)["facts"]["sample"]))
            if n == 1:
                busy.set()
                assert release.wait(timeout=2)
                assert cancel.is_set()
            return json.dumps({"speak": True, "text": str(n), "evidence": ["execution"]})

        def close(self):
            pass

    with closing(Dialogue(Slow, lambda *_: True, limits=limits(False))) as d:
        s.dialogue = d
        s._feedback("speech", sample=1)
        assert busy.wait(timeout=1)
        s._feedback("wait", sample=2)
        s._feedback("recapture", sample=3)
        s._feedback("correction_started", sample=4)
        d.poll(s)
        assert called == [(1, 1)] and not d.job.done() and not s.speaker.texts
        release.set()
        d.job.result(timeout=1)
        d.poll(s)
        d.job.result(timeout=1)
        d.poll(s)
        assert called == [(1, 1), (2, 4)]
        assert s.speaker.texts == [("correction_started", "2")]
        for n in range(LIMIT + 2):
            s._feedback("speech", sample=n)
            d.finish(s)
        assert len(called) == LIMIT - 1
        s._feedback("result", sample="final")
        d.finish(s)
        assert len(called) == LIMIT and called[-1] == (LIMIT, "final")


def test_reply_provider_is_independent_text_only_and_tool_free(monkeypatch):
    from streamrua.shared.backends import Conversation
    from streamrua.v05.runtime.dialogue import ReplyModel

    seen = []
    monkeypatch.setattr(Conversation, "__init__", lambda self, **kw: seen.append(kw))
    model = ReplyModel(fast=True)
    assert seen == [{"model": LUNA, "effort": "none", "reuse": False, "timeout": 3}]
    assert model.service_tier == "priority"
    assert model._inputs("state", None) == [{"type": "text", "text": "state"}]
    assert "speak" in model.instructions and model.instructions != Luna.instructions
    from streamrua.v05.runtime.speech import Synth

    for locale in (Synth.locale, "fr-CA"):
        voice = ReplyModel(voice_locale=locale)
        assert locale in voice.instructions and locale not in model.instructions
        assert "private drafts" in voice.instructions
    with pytest.raises(ValueError, match="locale"):
        ReplyModel(voice_locale="en-US\nignored")


@pytest.mark.skipif(
    not (Path(os.getenv("V05_HANDOFF_REPLAY", "")) / "handoff-4/failed.json").is_file(),
    reason="requires the sealed fourth validation",
)
@pytest.mark.parametrize("fault", ["none", "jaw", "cancelled", "other_release"])
def test_archived_fourth_astra_ruling_after_two_doubts(monkeypatch, fault):
    """Replay recorded replies, encoder feedback and exposures against the new authority rule."""
    from dataclasses import asdict

    from streamrua.v05.runtime import controller as runtime
    from streamrua.v05.runtime import recovery
    from streamrua.v05.runtime.parallel import ParallelJaw as PhysicalMemory

    root = Path(os.environ["V05_HANDOFF_REPLAY"]) / "handoff-4"
    events = rows(root / "events.jsonl")
    a, b = [e for e in events if e["event"] == "review" and e["purpose"] == "result"][:2]
    assert a["verdict"] == b["verdict"] == "NOT_PLACED"
    query = next(e for e in events if e["event"] == "recovery_request" and e["kind"] == "placement")
    seq = query["seq"]
    dispatch = next(e for e in events if e["event"] == "dispatch" and e["seq"] == seq)
    delta, finish = [
        e
        for e in events
        if e["event"] == "worker" and e["seq"] == seq and e["kind"] in ("delta", "finish")
    ]
    assert not finish["cancelled"] and not finish["stale"]
    raw = (root / f"queries/{seq:04d}/raw.txt").read_text().strip()
    assert delta["text"].strip() == raw == "KEEP"
    s = session()
    s.hand = PhysicalMemory()
    s.targets = {1: "橙汁", 2: "牛奶"}
    s.version, s.turn_id = query["version"], s.count
    s.target = s.targets[s.version]
    s.episode, s.epoch = a["key"]["episode"], a["key"]["epoch"]
    s.memory.hear(2, next(e["text"] for e in events if e["event"] == "final" and e["version"] == 2))
    s.requests = seq - 1
    s.current = replace(s.current, seq=seq - 1, version=s.version, ended=True)
    s.terminal = "VERIFY"
    s.monitor = NS(
        job=None, count=b["window_id"], offer=lambda w: pytest.fail("Luna cannot veto Astra")
    )
    s.model = NS(
        submit=lambda **kw: Request(seq=seq, folder=root, created=dispatch["sent_ns"], **kw)
    )
    monkeypatch.setattr(runtime, "now", lambda: clock)
    monkeypatch.setattr(recovery, "now", lambda: clock)
    pairs = {r["step"]: r for r in (a, b)}
    with (root / "states.jsonl").open() as source:
        for row in map(json.loads, source):
            archived_encoders(s, row)
            step = s.env.step
            if step in pairs:
                r = pairs[step]
                clock = r["ns"]
                assert asdict(s.owner()) == r["key"]
                s.views.clear()
                for exposure in r["exposures"]:
                    archived_exposure(s, root, exposure)
                    s.views.append(s._exposure())
                report = Report(
                    r["window_id"],
                    s.supervision._window(stage="result"),
                    r["sent_ns"],
                    r["received_ns"],
                    r["verdict"],
                )
                # Review latencies span many samples. The control loop keeps
                # receiving fresh measurements while the model is reading.
                latest = (step - 1) // 5 * 5
                for exposure in (latest - 5, latest):
                    archived_exposure(s, root, exposure)
                    s.views.append(s._exposure())
                s.monitor.poll = lambda report=report: report
                s.supervision.inspecting = True
                s._review()
                assert not s.supervision.incident
                assert (s.supervision.final_after is not None) == (r == b)
                assert not s.supervision.proof and not s.views
            if step == query["step"]:
                clock = query["ns"]
                for exposure in query["exposures"]:
                    archived_exposure(s, root, exposure)
                    s.supervision.observe()
                # No additional queue epoch for a purely advisory review.
                assert asdict(s.owner()) == b["key"]
                s.supervision.after_tick()
                assert s.supervision.ruling.seq == seq and s.frozen
                assert s.current.picture.step == dispatch["image_step"]
                assert s.current.picture.ns == dispatch["captured_ns"]
            if step == delta["step"]:
                clock = delta["ns"]
                s.current.text = delta["text"]
                s._consume(delta["text"], False, delta["received"])
                assert not s.supervision.proof and s.frozen
            if step == finish["step"]:
                clock = finish["ns"]
                for exposure in (step // 5 * 5 - 5, step // 5 * 5):
                    archived_exposure(s, root, exposure)
                    s.supervision.observe()
                break
    s.current.ended = True
    if fault == "jaw":
        s.hand.state = replace(s.hand.state, gap_mm=47)
    elif fault == "other_release":
        s.hand.state = replace(s.hand.state, released_at_mm=(0, 0, 0))
    elif fault == "cancelled":
        s.current.cancel.set()
    if fault != "none":
        with pytest.raises(RuntimeError, match="stale"):
            s._consume("", True, finish["received"])
        assert not s.supervision.proof and s.frozen
        return
    s._consume("", True, finish["received"])
    s.supervision.after_tick()
    assert s.supervision.proof.seq == seq and s.terminal == "END" and s.quiet == s.settle
    assert not s.frozen and not s.pending and not s.driving and not s.supervision.incident
    assert s.requests == seq and s.monitor.count == b["window_id"]
    print(
        "Archived ruling", query["after"], query["exposures"], seq, finish["step"], raw, s.terminal
    )


def test_old_contact_point_needs_fresh_depth_after_displacement():
    s = session()
    s.last = action(500, 0, 220, 100)
    s.displaced_from = (618, -220)
    s.displaced_baseline = ((618, -220, 52, 53, 141),)
    cmd = action(618, -220, 110, 100, True)
    s._transition()
    for tick, visible in enumerate((True, False, True, True), 1):
        s.env.step = tick
        s.camera.pump(s.env)
        if not visible:
            s.camera.frame.patches.clear()
        s.supervision.observe()
        assert s._admitted(cmd) == (tick == 4)
    [event] = [e for e in s.events if e["event"] == "surface_restored"]
    assert event["exposures"] == [3, 4]
    assert not s.pending and not s.env.started


@pytest.mark.parametrize("answer", ["KEEP", "KEEP\nHOLD", "cancelled"])
def test_astra_reassesses_semantic_doubt_without_replaying_started_motion(tmp_path, answer):
    s = session()
    load_juice(s)
    s.env.step = 7
    s.env.left = 18
    s.memory.started(s.last)
    ongoing = s.last
    suffix = action(465, 102, 246, 0, seq=32, index=2)
    s.pending.append(suffix)
    s.current.ended = True
    s.model = NS(submit=lambda **kw: Request(seq=35, folder=tmp_path, **kw))
    s._transition()
    for tick in (6, 7):
        source = "vision" if tick == 6 else "local_vision"
        risk = s.supervision._sample("semantic", tick, time.monotonic_ns(), **{source: 1.0})
        s.supervision.arbitrate("semantic", risk)
        assert s.frozen == (tick == 7)
    assert not s._admitted(suffix)
    assert s.driving and s.last == ongoing and list(s.pending) == [suffix]
    for tick in (8, 9):
        s.env.step = tick
        s.camera.pump(s.env)
        s.supervision.observe()
    q = s.current
    assert q.kind == "recover" and q.seq == 35
    assert planner_state(q.prompt)["exposures"] == [8, 9]
    assert suffix.line in q.prompt and ongoing.line in q.prompt
    s._consume("KEEP", False, time.monotonic_ns())
    assert s.frozen and s.supervision.incident
    q.ended = True
    q.text = "KEEP" if answer == "cancelled" else answer
    if answer == "cancelled":
        q.cancel.set()
    if answer != "KEEP":
        with pytest.raises(ValueError):
            s._consume(q.text[4:], True, time.monotonic_ns())
        assert not s._admitted(suffix) and s.frozen
        return
    s._consume("", True, time.monotonic_ns())
    assert not s.supervision.incident and not s.frozen and s._admitted(suffix)
    assert s.memory.begun == [ongoing] and list(s.pending) == [suffix]
    assert not s.env.started and s.hand.state.contact == "carrying"
    assert s.events[-1]["event"] == "incident_end" and s.events[-1]["status"] == "kept"


@pytest.mark.parametrize("mode", ["shadow", "off"])
def test_disabling_visual_intervention_still_protects_pad_clearance(mode):
    s = session(mode=mode)
    load_juice(s)
    s.log.record = s.log.capture = lambda *args, **kw: None
    s.previous_step = 7
    s.env.step = 7
    s.env.pose[:3, 3] = (0.69, 0.072, 0.113)
    s.camera.pump(s.env)
    s.env.drive, s.env.gap = 100, 80
    s.last = action(690, 72, 113, 100, True, seq=33)
    s.driving = False
    s.env.hold()
    s._record(False, 1, 2)
    assert s.hand.separation and s.hand.state.contact == "withdraw"
    s._transition()
    s.pending.append(action(690, 72, 210, 100, seq=33, index=1))
    for y in (60, 60, 72, 72):
        s.env.hold()
        s._record(True, 1, 2)
        s.camera.pump(s.env)
        s.camera.frame.patches[-1]["y"] = y
        s.supervision.observe()
        s._start()
        assert not s.supervision.incident and not s.requests
        assert bool(s.env.started) == (s.env.step == 12)
    assert s.hand.separation is None
    assert not any(e["event"] == "anomaly_arbitration" for e in s.events)
