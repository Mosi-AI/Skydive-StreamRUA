"""Offline protocol and evidence tests. Never create a robot, user run or model."""

import json
import threading
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace as NS

import pytest

from streamrua.v05.audit import verify_files
from streamrua.v05.catalog import DEMOS, check_audio
from streamrua.v05.chat import backend
from streamrua.v05.evidence import Payload
from streamrua.v05.ledger import attempt
from streamrua.v05.pipeline import Pipeline
from streamrua.v05.protocol import Program


@dataclass(frozen=True)
class Number:
    n: int


def test_packet_boundaries_and_new_instruction():
    class Sink:
        def event(self, name, **kw):
            events.append((name, kw))

    events = []
    env = NS(
        info={"hz": 10},
        step=32,
        start=lambda m: None,
        parse=lambda s: Number(int(s)),
        compatible=lambda m: m.n != 8,
        preview=lambda m: True,
        interrupt=lambda: None,
    )
    s = Pipeline(None, "test", env, None, None, Sink(), None, clips=("a", "b"))
    s.current = NS(seq=1, version=1, kind="speech", created=10)
    s.version = 1
    s.parser = s._program()

    def emit(delta):
        for result in s.parser.feed(delta):
            s._line(*result, 100)
        s._start()

    emit("REP")
    emit("LACE\n1")
    assert not s.driving
    emit("2\n3\nGUARD 5\n8\nNEXT\n")
    assert s.driving and s.last.line == "12" and s.hint.line == "3"
    s._interrupt(2, 120)
    assert s.driving and [s._admitted(cmd) for cmd in s.pending] == [True, False, False]
    s.version = 2
    s.current = NS(seq=2, version=2, kind="speech", created=50)
    s.parser = s._program()
    emit("REPLACE\n9")
    assert s.last.seq == 1 and s.driving and s.waiting
    emit("7\nEND\n")
    assert s.last.seq == 2 and s.last.line == "97" and not s.pending
    assert [e["line"] for k, e in events if k == "discard"] == ["3", "GUARD 5", "8"]
    assert [e["line"] for k, e in events if k == "interrupt"] == ["12"]
    s.parser = s._program()
    emit("HOLD\n")
    assert not s.driving and s.paused


def test_next_and_feedback():
    p = Program(int)
    assert list(p.feed("APPEND\n1\n2\nNE")) == [
        (-1, "APPEND", None),
        (0, "1", 1),
        (1, "2", 2),
    ]
    assert list(p.feed("XT", final=True)) == [(2, "NEXT", None)]
    with pytest.raises(ValueError):
        list(Program(int).feed("KEEP\n1", final=True))


def test_measured_lead_covers_remaining_execution():
    env = NS(info={"hz": 20}, step=10, remaining=lambda: 2, duration=lambda p, m: m.n)
    s = Pipeline(None, "test", env, None, None, None, None, clips=("a",))
    s.last = NS(move=Number(3))
    s.driving = True
    s.pending.append(NS(move=Number(2)))
    s.periods.extend([100_000_000, 95_000_000, 101_000_000])
    assert s.runway() == 8.0 and s.runway() > s.planning_window()
    s.first_moves_s = [2, 3, 6, 6, 7]
    assert s.runway() <= s.planning_window()


def test_archive_and_one_attempt(tmp_path):
    for key in DEMOS:
        check_audio(key)
    opts = {"showcase": True, "task": "juice"}
    with pytest.raises(EOFError), attempt(tmp_path, "libero", opts) as folder:
        raise EOFError()
    assert verify_files(folder) == 2
    with (
        pytest.raises(RuntimeError, match="single"),
        attempt(tmp_path, "libero", opts),
    ):
        pytest.fail("Re-entered a spent slot")
    with pytest.raises(ValueError), attempt(tmp_path, "twin", opts):
        pytest.fail("Wrong scene")


def test_loopback_stream_and_image_order(monkeypatch):
    seen = {}

    class Endpoint(BaseHTTPRequestHandler):
        def do_POST(self):
            seen["path"] = self.path
            seen["request"] = json.loads(
                self.rfile.read(int(self.headers["Content-Length"]))
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(
                b':ping\r\n\r\ndata: {"choices":[{"delta":{"content":"KE"}}]}\n\n'
                b'data: {"choices":[{"delta":{"content":"EP"}}]}\n\ndata: [DONE]\n\n'
            )

    monkeypatch.delenv("STREAMRUA_API_KEY", raising=False)
    with HTTPServer(("127.0.0.1", 0), Endpoint) as server:
        thread = threading.Thread(target=server.handle_request, daemon=True)
        thread.start()
        actor = backend(f"http://127.0.0.1:{server.server_port}/v1")(
            model="test", timeout=2
        )
        actor.prepare_request(1, None)
        actor.first_image = Payload(b"a", 1)
        assert list(actor.stream("text", Payload(b"b", 2), threading.Event())) == [
            "KE",
            "EP",
        ]
        actor.close()
        thread.join(timeout=2)
    assert seen["path"] == "/v1/chat/completions"
    parts = seen["request"]["messages"][0]["content"]
    assert [p["image_url"]["url"].split(",")[1] for p in parts[1:]] == ["YQ==", "Yg=="]
    with pytest.raises(ValueError):
        backend("http://example.invalid/v1")
