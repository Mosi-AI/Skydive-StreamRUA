"""Protocol boundary tests. No model, media generation or simulation."""

import io
import json
import queue
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing
from types import SimpleNamespace

import pytest

from streamrua.v05.evidence import Payload, Picture
from streamrua.v05.model import CameraThread, Cancellation, Inference, Lane


class BlockUntilWoken(queue.Queue):
    """No timeout polling. Require a real queue notification."""

    def __init__(self):
        super().__init__()
        self.waiting = threading.Event()

    def get(self, *args, **kwargs):
        self.waiting.set()
        return super().get(timeout=3)


def test_signal_wakes_idle_decoder_and_only_writer_sends_interrupt():
    actor = CameraThread.__new__(CameraThread)
    actor._queue = BlockUntilWoken()
    actor.process = SimpleNamespace(stdin=io.StringIO())
    actor._thread = "current"
    actor._rounds = actor._index = 0
    actor.model = "protocol-test"
    actor.metadata = {"effort": "low"}
    actor.timeout = 5
    actor.reuse = True
    actor._rpc = lambda *args: {"turn": {"id": "waiting"}}
    cancel = Cancellation(actor.wake)
    with ThreadPoolExecutor(1) as thread:
        task = thread.submit(list, actor.stream("hello", Payload(b"", 0), cancel))
        assert actor._queue.waiting.wait(2)
        cancel.set()
        original = cancel.signal_ns
        cancel.set()
        assert task.result(timeout=1) == []
    assert cancel.signal_ns == original <= actor.turn["interrupt_sent_ns"]
    assert actor._thread is None and not actor.turn["resume"]
    assert actor._queue.empty()
    msg = json.loads(actor.process.stdin.getvalue())
    assert msg["method"] == "turn/interrupt"
    assert msg["params"] == {"threadId": "current", "turnId": "waiting"}


class Port:
    """The only possible output here is an observation receipt."""

    def __init__(self, **kwargs):
        self.metadata = {}
        self.turn = {"status": "completed", "resume": True}
        self.preparing = threading.Event()
        self.closed = False
        self.calls = 0

    def prepare_request(self, *args):
        self.preparing.set()

    def stream(self, *args):
        self.calls += 1
        yield "READY"

    def close(self):
        self.closed = True


def submit(model, frame, i):
    return model.submit(
        lane=0,
        previous=None,
        version=i,
        kind="prefill",
        prompt="camera only",
        step=i,
        picture=Picture(i, 0, "reading", "encoders", str(i), frame),
    )


def drain(model, req):
    deadline = time.monotonic() + 2
    while not req.ended:
        list(model.poll())
        if time.monotonic() > deadline:
            raise TimeoutError("Decoder blocked")
        time.sleep(0.001)


def test_cancel_during_encoding_never_sends_query(tmp_path):
    frame = Future()
    (tmp_path / "queries").mkdir()
    with closing(Inference(tmp_path, Port)) as model:
        req = submit(model, frame, 1)
        actor = model.lanes[0].actor
        try:
            assert actor.preparing.wait(2)
            req.cancel.set()
        finally:
            frame.set_result(Payload(b"exact", 14))
        drain(model, req)
        assert not req.trusted and actor.calls == 0
    assert (req.folder / "raw.txt").read_bytes() == b""
    assert (req.folder / "image.png").read_bytes() == b"exact"


def test_file_latency_not_a_decoder_barrier(tmp_path, monkeypatch):
    frame = Future()
    frame.set_result(Payload(b"first", 0))
    (tmp_path / "queries").mkdir()
    started, release = threading.Event(), threading.Event()
    original = Lane._raw

    def stalled(folder, text):
        started.set()
        assert release.wait(4)
        original(folder, text)

    monkeypatch.setattr(Lane, "_raw", staticmethod(stalled))
    with closing(Inference(tmp_path, Port)) as model:
        try:
            first = submit(model, frame, 1)
            drain(model, first)
            assert started.wait(2)
            second = submit(model, frame, 2)
            drain(model, second)
            assert model.lanes[0].actor.calls == 2
        finally:
            release.set()
    for req in (first, second):
        assert (req.folder / "raw.txt").read_text() == "READY"
        assert (req.folder / "image.png").read_bytes() == b"first"


def test_archive_error_fails_run_and_closes_both_lanes(tmp_path, monkeypatch):
    frame = Future()
    frame.set_result(Payload(b"pixels", 0))
    (tmp_path / "queries").mkdir()

    def fail(*args):
        raise OSError("test error")

    monkeypatch.setattr(Lane, "_raw", fail)
    model = Inference(tmp_path, Port)
    submit(model, frame, 1)
    with pytest.raises(RuntimeError, match="record model evidence") as err:
        model.close()
    assert isinstance(err.value.__cause__, OSError)
    assert all(lane.actor.closed for lane in model.lanes)
    with pytest.raises(RuntimeError, match="record model evidence"):
        list(model.poll())


def test_stop_archives_every_late_receipt_without_interpreting_it(tmp_path):
    from streamrua.v05.evidence import Log
    from streamrua.v05.release.run import _close_planner

    started = threading.Event()

    class Late(Port):
        def stream(self, prompt, image, cancel):
            yield "REPLACE\n"
            started.set()
            assert cancel.wait(timeout=3)
            yield "OBSERVE\n"

    frame = Future()
    frame.set_result(Payload(b"pixels", 0))
    with closing(Log(tmp_path)) as log:
        model = Inference(tmp_path, Late)
        try:
            req = submit(model, frame, 2)
            assert started.wait(2)
        finally:
            _close_planner(model, SimpleNamespace(step=17), log)
    events = [
        json.loads(row) for row in (tmp_path / "events.jsonl").read_text().splitlines()
    ]
    assert [e["kind"] for e in events] == ["begin", "delta", "delta", "finish"]
    assert all(e["event"] == "worker" and e["stale"] for e in events)
    assert all((e["step"], e["version"], e["seq"]) == (17, 2, req.seq) for e in events)
    assert events[-1]["cancelled"] and not req.trusted
    assert req.text == (req.folder / "raw.txt").read_text() == "REPLACE\nOBSERVE\n"
    assert list(model.poll()) == []
