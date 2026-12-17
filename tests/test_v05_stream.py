"""CPU-only protocol tests. Tokens are integers with no robot semantics."""

import json
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
from types import SimpleNamespace
from typing import ClassVar

import pytest

from streamrua.bench.astra import Astra
from streamrua.v05 import TURNS
from streamrua.v05.audit import _controls, _inspect_jobs, rows, verify_files
from streamrua.v05.evidence import Camera, Log
from streamrua.v05.hearing import Heard
from streamrua.v05.ledger import CAP, SOUNDS, attempt, register
from streamrua.v05.model import CameraThread, Inference
from streamrua.v05.protocol import Action, Lines, Memory
from streamrua.v05.session import Session


@dataclass(frozen=True)
class Token:
    value: int


def parse(s):
    if not s.isdecimal():
        raise ValueError(s)
    return Token(int(s))


def test_arbitrary_delta_boundaries():
    parser = Lines(parse)
    assert list(parser.feed("8")) == []
    assert list(parser.feed("4\r\n\n1")) == [(0, "84", Token(84))]
    assert list(parser.feed("2\nOB")) == [(1, "12", Token(12))]
    assert list(parser.feed("SERVE", final=True)) == [(2, "OBSERVE", None)]
    with pytest.raises(ValueError):
        list(parser.feed("\n8\n"))


@pytest.mark.parametrize(
    "body", ["40", "", "END\nEND\n", "3\n!!!", "0\n1\0\n", "0\nOBSERVE\n4", "7\n" * 33]
)
def test_reject_bad_boundaries(body):
    with pytest.raises(ValueError):
        list(Lines(parse).feed(body, final=True))


def test_budget_survives_failure_and_parallel_calls(tmp_path):
    with pytest.raises(ZeroDivisionError), attempt(tmp_path, "dojo", {}) as folder:
        _ = 1 / 0
    assert verify_files(folder) >= 2
    assert (
        json.loads((folder / "failed.json").read_text())["error"] == "ZeroDivisionError"
    )

    def claim(_):
        try:
            return register(tmp_path, "dojo")[0]
        except RuntimeError:
            return None

    with ThreadPoolExecutor(5) as threads:
        got = list(threads.map(claim, range(5)))
    assert sorted(v for v in got if v) == list(range(2, CAP + 1))
    assert register(tmp_path, "twin")[0] == 1
    with pytest.raises(ValueError):
        register(tmp_path, "../dojo")
    (folder / "failed.json").write_text("{}")
    with pytest.raises(ValueError, match="Changed evidence"):
        verify_files(folder)


class Meter:
    instructions = "Only laboratory numeric tokens."
    info: ClassVar[dict] = {"hz": 100, "offline_film": True}
    step = 0
    active = None
    photos = 0
    color = 4
    parse = staticmethod(parse)

    def image(self):
        from PIL import Image

        self.photos += 1
        return Image.new("RGB", (4, 4), (self.color, 0, 0))

    def observe(self):
        return f"meter sample {self.step}"

    def proprioception(self):
        return f"counter {self.step}"

    def state(self):
        return {"step": self.step, "audit_only": "NEVER_SHOW"}

    def hold(self):
        self.step += 1

    def start(self, value):
        self.active = value

    def tick(self):
        self.step += 1
        return False

    def interrupt(self):
        self.active = None

    def cue(self, *args):
        return False


def test_fresh_depth_unchanged_pixels(tmp_path):
    pytest.importorskip("PIL")
    env = Meter()
    with closing(Camera(tmp_path)) as camera:
        a = camera.sense(env)
        assert camera.sense(env) is a
        env.hold()
        b = camera.sense(env)
        env.hold()
        env.color = 5
        c = camera.sense(env)
        assert a.ready is b.ready and a.sensors != b.sensors
        assert c.ready is not a.ready and c.rgb != a.rgb and env.photos == 3


def test_no_unstarted_lines_in_history():
    mem = Memory()
    mem.hear(1, "A")
    mem.started(Action(1, 1, 0, "18", Token(18)))
    shot = SimpleNamespace(sensors="measured", encoders="actual", rgb="x")
    text = mem.prompt(
        instructions="NUM", picture=shot, original=None, previous=None, warm=True
    )
    assert "18" in text and "User 1: A" in text and "User 2" not in text
    with pytest.raises(RuntimeError):
        mem.hear(3, "B")
    mem.hear(2, "B")
    assert "Current user 2 (verbatim ASR): B" in mem.prompt(
        instructions="NUM", picture=shot, original=None, previous=None
    )


class Pipe:
    def __init__(self, **kwargs):
        self.metadata = {}
        self.turn = {"status": "completed", "resume": True}
        self.previous = None

    def prepare_request(self, seq, prev):
        self.previous = prev

    def stream(self, prompt, image, cancel):
        if "Observation prefill only" in prompt:
            yield "READY"
        elif "verbatim ASR): alpha" in prompt:
            yield "8\n9\n"
            cancel.wait(1)
            yield "13\nEND"
        else:
            yield "4"
            yield "2\nEND"

    def close(self):
        pass


class Port:
    onset = 0

    def __init__(self):
        self.q = queue.SimpleQueue()

    def poll(self):
        while not self.q.empty():
            yield self.q.get()

    def emit(self, kind, version, text=""):
        stamp = time.monotonic_ns()
        if kind == "onset":
            self.onset = stamp
        self.q.put(Heard(kind, version, stamp, 640, text, self.onset))


def wait_for(session, ok):
    end = time.monotonic() + 4
    while not ok():
        session.collect()
        if time.monotonic() > end:
            raise TimeoutError("Missing callback")
        time.sleep(0.002)


def test_release_after_speech_only_and_cancel_during_decode(tmp_path):
    pytest.importorskip("PIL")
    env, port = Meter(), Port()
    with (
        closing(Log(tmp_path)) as log,
        closing(Camera(tmp_path)) as camera,
        closing(Inference(tmp_path, Pipe)) as model,
    ):
        s = Session(tmp_path, "twin", env, model, port, log, camera)
        t = time.monotonic_ns()
        s._record(True, t, t)
        s.listening = 1
        port.emit("onset", 1)
        port.emit("partial", 1, "alpha")
        s.inputs()
        assert s.current is None
        port.emit("final", 1, "alpha")
        s.inputs()
        s.collect()
        wait_for(s, lambda: len(s.pending) == 2)
        old = s.current
        s._advance()
        assert env.active == Token(8) and not old.ended
        s.listening = 2
        port.emit("onset", 2)
        s.inputs()
        assert env.active is None and old.cancel.is_set() and not s.pending
        s._advance()
        wait_for(s, lambda: s.prefill.ended and old.ended)
        assert (
            not s.pending and s.last.version == 1 and s.current.text.endswith("13\nEND")
        )
        assert "beta" not in s.prefill.prompt and "NEVER_SHOW" not in s.prefill.prompt
        port.emit("final", 2, "beta")
        s.inputs()
        s.collect()
        wait_for(s, lambda: s.current.ended)
        assert s.current.previous == 2 and s.current.reuse_image
        s._advance()
        assert env.active == Token(42)
    events = rows(tmp_path / "events.jsonl")
    finals = [e for e in events if e["event"] == "final"]
    jobs, times = _inspect_jobs(tmp_path, events, finals)
    r = rows(tmp_path / "states.jsonl")
    assert [v["hold"] for v in r] == [True, False, True, False]
    assert len(_controls(events, r, jobs, times, finals, "stream")) == 2
    assert [e["line"] for e in events if e["event"] == "discard"] == ["9"]
    assert any(e.get("stale") and e.get("text") == "13\nEND" for e in events)
    r[-1]["line"] = "13"
    with pytest.raises(ValueError, match="stale"):
        _controls(events, r, jobs, times, finals, "stream")
    (tmp_path / "queries/0003/raw.txt").write_text("42\n99\nEND")
    with pytest.raises(ValueError, match="mismatch"):
        _inspect_jobs(tmp_path, events, finals)


def test_prefix_needs_capacity_and_receipt(monkeypatch):
    def init(self, **kwargs):
        self._thread = "initial"
        self.metadata = {}

    def reply(self, text, image, cancel):
        self.turn = {"status": "completed", "thread": self._thread or "renewed"}
        if text:
            self.turn["usage"] = {"totalTokens": int(text)}
        yield "OK"

    monkeypatch.setattr(Astra, "__init__", init)
    monkeypatch.setattr(Astra, "stream", reply)
    model = CameraThread(reuse=True, steer=True)
    for i in range(1, 17):
        model.prepare_request(i, i - 1 if i > 1 else None)
        assert list(model.stream("24576", None, threading.Event())) == ["OK"]
        assert model.turn["resume"] is (i < 16)
    for seq, size in enumerate(["", "0", "24577"], 17):
        model.prepare_request(seq, None)
        list(model.stream(size, None, threading.Event()))
        assert model._thread is None and not model.turn["resume"]


def test_interruption_reuses_completed_context_without_second_prefill(tmp_path):
    pytest.importorskip("PIL")
    env, port = Meter(), Port()
    with (
        closing(Log(tmp_path)) as log,
        closing(Camera(tmp_path)) as camera,
        closing(Inference(tmp_path, Pipe)) as model,
    ):
        s = Session(tmp_path, "twin", env, model, port, log, camera)
        t = time.monotonic_ns()
        s._record(True, t, t)
        s.listening = 1
        port.emit("onset", 1)
        port.emit("final", 1, "first")
        s.inputs()
        s.collect()
        wait_for(s, lambda: s.current.trusted)
        s._advance()
        s.listening = 2
        port.emit("onset", 2)
        s.inputs()
        s._advance()
        assert s.prefill is None and not s.pending and not s.driving
        assert model.sequence == 1
        port.emit("final", 2, "next")
        s.inputs()
        s.collect()
        wait_for(s, lambda: s.current.ended)
        assert s.current.previous == 1 and s.current.picture.step == env.step
        assert "INTERRUPTED" in s.current.prompt
        assert "Current user 2 (verbatim ASR): next" in s.current.prompt


def test_registered_audio_is_fixed():
    from streamrua.bench.recorder import hashfile

    manifest = json.loads((SOUNDS / "credits.json").read_text())["clips"]
    assert set(manifest) == {
        f"{scene}/{i}.wav" for scene, n in TURNS.items() for i in range(1, n + 1)
    }
    assert all(hashfile(SOUNDS / k) == item["sha256"] for k, item in manifest.items())
