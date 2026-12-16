"""Loopback integration tests for the console and the local recording player."""

import json
import socket
import struct
import sys
import threading
from io import StringIO
from contextlib import closing
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

import pytest
from streamrua.live import Server, terminal
from tools import preview


def request(server, path, *, headers=None, body=None, method=None, truncated=False):
    method = method or ("POST" if body is not None else "GET")
    with closing(HTTPConnection(*server.server_address, timeout=5)) as conn:
        conn.request(method, path, body=body, headers=headers or {})
        if truncated:
            conn.sock.shutdown(socket.SHUT_WR)
        with conn.getresponse() as response:
            return response.status, response.headers, response.read()


@pytest.fixture
def console(gate):
    with closing(Server(gate, port=0, voice=None)) as app:
        assert app.http.server_address[0] == "127.0.0.1"
        yield app


def test_offline_console_font(console):
    status, headers, body = request(console.http, "/fonts/SkydiveHan.ttf")
    assert status == 200 and headers["Content-Type"] == "font/ttf"
    assert body[:4] == b"\x00\x01\x00\x00"
    assert request(console.http, "/fonts/../cases.json")[0] == 404
    assert request(console.http, "/fonts/DM-Sans.ttf")[0] == 404


def test_console_idle_reset_only(console, monkeypatch):
    from http.server import BaseHTTPRequestHandler

    handler = console.http.RequestHandlerClass
    client = handler.__new__(handler)

    def reset_on_read(self):
        raise ConnectionResetError

    def reset_in_request(self):
        self.raw_requestline = b"POST /command HTTP/1.1\r\n"
        raise ConnectionResetError

    monkeypatch.setattr(BaseHTTPRequestHandler, "handle_one_request", reset_on_read)
    client.handle_one_request()
    assert client.close_connection
    monkeypatch.setattr(BaseHTTPRequestHandler, "handle_one_request", reset_in_request)
    with pytest.raises(ConnectionResetError):
        client.handle_one_request()


def test_console_only_accepts_loopback_and_same_origin(console, gate):
    for host in ("localhost:9000", "127.0.0.1:9000", "[::1]:9000"):
        headers = {"Host": host, "Origin": f"http://{host}"}
        status, response, page = request(console.http, "/", headers=headers)
        assert status == 200 and console.key.encode() in page
        assert b"SESSION_TOKEN" not in page
        assert response["Cache-Control"] == "no-store"
        assert response["X-Frame-Options"] == "DENY"

    for headers in (
        {"Host": "example.invalid"},
        {"Host": "localhost.example.invalid"},
        {"Host": "user@localhost"},
        {"Host": "localhost:bad"},
        {"Host": "localhost:65536"},
        {"Host": "localhost?query"},
        {"Host": "localhost", "host": "localhost"},
        {"Host": "localhost:9000", "Origin": "http://localhost:9001"},
        {"Origin": "https://example.invalid"},
        {"Origin": "null"},
        {"Origin": ""},
    ):
        for path in ("/", "/state", "/frames", "/inputs"):
            status, response, body = request(console.http, path, headers=headers)
            assert status == 403 and console.key.encode() not in body
            assert "Access-Control-Allow-Origin" not in response
        headers["X-StreamRUA"] = console.key
        assert request(console.http, "/command", headers=headers, body=b"")[0] == 403
        for path in ("/inputs/list", "/inputs/7"):
            assert request(console.http, path, headers=headers)[0] == 403
    assert not gate.commands and not gate.dispatcher.offers


def test_private_inputs_require_one_session_token(console, gate, monkeypatch):
    status, headers, page = request(console.http, "/inputs")
    assert status == 200 and headers["Content-Type"].startswith("text/html")
    assert headers["Cache-Control"] == "no-store"
    assert headers["X-Frame-Options"] == "DENY"
    assert b"connect-src 'self'" in page and b"INPUT_DATA_HERE" not in page
    auth = {"X-StreamRUA": console.key}
    for bad in ({}, {"X-StreamRUA": "wrong"}, {**auth, "x-streamrua": console.key}):
        for path in ("/inputs/list", "/inputs/7"):
            status, headers, body = request(console.http, path, headers=bad)
            assert status == 403 and json.loads(body) == {}
            assert "Access-Control-Allow-Origin" not in headers
    for suffix in ("7", "-1", "1.5", "00000000007", "list/7", "7?seq=8", "../"):
        assert request(console.http, "/inputs/" + suffix, headers=auth)[0] == 404

    # Isolate HTTP routing. The archive and its disclosure rules are tested separately.
    gate.log.events = [{"event": "handover", "seq": 7, "step": 41}]
    console.recent.add(dict(seq=7, kind="command"), {}, ())
    monkeypatch.setattr(console.recent, "get", lambda seq: dict(seq=seq, text="牛奶"))
    for path, expected in (
        ("/inputs/list", dict(model=gate.checkpoint, requests=[dict(seq=7, first=42)])),
        ("/inputs/7", dict(seq=7, text="牛奶")),
    ):
        status, headers, body = request(console.http, path, headers=auth)
        assert status == 200 and json.loads(body) == expected
        assert console.key.encode() not in body
        assert headers["Cache-Control"] == "no-store"
        assert headers["Content-Type"] == "application/json"
        assert "Access-Control-Allow-Origin" not in headers


def test_voice_binds_utterance_to_the_version_at_press(gate):
    microphone = SimpleNamespace(start=gate.begin_audio)
    with closing(Server(gate, port=0, voice=microphone)) as app:

        def start(headers):
            return request(
                app.http,
                "/voice/start",
                headers={"X-StreamRUA": app.key, **headers},
                body=b"",
            )[0]

        uid = {"X-Utterance": "u1"}
        version = {"X-Request-Version": "1"}
        for invalid in (
            uid,
            version,
            {**uid, "X-Request-Version": "0"},
            {**uid, "X-Request-Version": "nan"},
            {**uid, **version, "x-request-version": "2"},
            {**uid, **version, "x-utterance": "u2"},
        ):
            assert start(invalid) == 409
        assert gate.spoken is None
        assert start({**uid, **version}) == 200
        assert gate.spoken == ("u1", 1)


def test_blank_line_while_paused_asks_model_to_resume(gate, monkeypatch):
    gate.submit("/pause", pause=True)
    gate.handover()
    assert gate.public()["phase"] == "paused"
    monkeypatch.setattr(sys, "stdin", StringIO("\n"))
    terminal(gate)
    assert gate.commands[-1]["text"] == "请解除暂停，恢复之前的任务。"
    assert gate.motion.phase == "paused" and gate.active < gate.requested
    assert gate.dispatcher.offers[-1].paused


def test_suggestions_follow_both_pads_of_the_current_grasp(console, gate):
    def held():
        status, _, body = request(console.http, "/state")
        assert status == 200
        return json.loads(body)["held"]

    contact = gate.frame.row["contacts"]["milk_1"]
    contact.update(left_pad=True, right_pad=False, grasp=True)
    assert held() is None
    contact["right_pad"] = True
    assert held() == "milk_1"
    contact["grasp"] = False
    assert held() is None


def test_command_authentication_and_version_guard(console, gate):
    command = json.dumps(
        {"text": "换成牛奶。", "version": 1}, ensure_ascii=False
    ).encode()
    for headers in ({}, {"X-StreamRUA": "wrong"}):
        assert (
            request(console.http, "/command", headers=headers, body=command)[0] == 403
        )

    headers = {
        "Host": "localhost:9000",
        "Origin": "http://localhost:9000",
        "X-StreamRUA": console.key,
        "Content-Type": "application/json",
    }
    status, _, body = request(console.http, "/command", headers=headers, body=command)
    assert status == 200 and json.loads(body) == {"version": 2}
    assert request(console.http, "/command", headers=headers, body=command)[0] == 409
    assert len(gate.dispatcher.offers) == 1
    status, _, body = request(console.http, "/state")
    state = json.loads(body)
    assert status == 200 and console.key.encode() not in body
    assert state["active"] == 1 and state["requested"] == 2
    assert state["commands"] == [{"text": "换成牛奶。", "source": "web", "version": 2}]
    assert not state["voice"]
    assert request(console.http, "/voice/start", headers=headers, body=b"")[0] == 404
    pause = b'{"text":"pause","version":2,"control":"pause"}'
    assert request(console.http, "/command", headers=headers, body=pause)[0] == 200
    assert gate.commands[-1]["control"] == "pause" and len(gate.dispatcher.offers) == 1


def test_invalid_commands_cannot_issue_actions(console, gate):
    headers = {"X-StreamRUA": console.key}
    for payload in (
        b"{",
        b"[]",
        b'{"text":"milk"}',
        b'{"text":1,"version":1}',
        b'{"text":" ","version":1}',
        rb'{"text":"\ud800","version":1}',
        b'{"text":"milk","version":null}',
        b'{"text":"milk","version":true}',
        b'{"text":"milk","version":1.0}',
        b'{"text":"milk","version":1,"control":"unknown"}',
        json.dumps({"text": "x" * 161, "version": 1}).encode(),
    ):
        assert (
            request(console.http, "/command", headers=headers, body=payload)[0] == 409
        )

    # Invalid framing must be rejected from the headers alone.
    for length in ("bad", "-1", "36001"):
        status, _, _ = request(
            console.http,
            "/command",
            body=b"",
            headers={**headers, "Content-Length": length},
        )
        assert status == 409
    command = b'{"text":"milk","version":1}'
    for extra in (
        {"content-length": str(len(command))},
        {"Transfer-Encoding": "chunked"},
    ):
        status, _, _ = request(
            console.http,
            "/command",
            body=b"",
            headers={**headers, "Content-Length": str(len(command)), **extra},
        )
        assert status == 409

    # Only an incomplete body needs EOF to unblock the server's read.
    status, _, _ = request(
        console.http,
        "/command",
        body=command,
        truncated=True,
        headers={**headers, "Content-Length": str(len(command) + 1)},
    )
    assert status == 409
    assert gate.active == gate.requested == 1
    assert not gate.commands and not gate.dispatcher.offers


def test_frame_stream_preserves_owner_and_pending_version(console, gate):
    with closing(HTTPConnection(*console.http.server_address, timeout=5)) as conn:
        conn.request("GET", "/frames")
        with conn.getresponse() as response:
            assert response.status == 200
            for i, payload in enumerate((b"first", b"second")):
                row = dict(gate.frame.row, step=45 + i, version=1, requested=i + 1)
                console.publish(row, payload)
                (length,) = struct.unpack("!I", response.read(4))
                frame = json.loads(response.read(length))
                assert (frame["step"], frame["active"], frame["requested"]) == (
                    45 + i,
                    1,
                    i + 1,
                )
                assert response.read(frame["length"]) == payload


def test_camera_subscriptions_survive_delayed_readers(console, gate):
    def post(step):
        console.publish(
            dict(gate.frame.row, step=step, version=1, requested=2), bytes([step])
        )

    def read(reply):
        (length,) = struct.unpack("!I", reply.read(4))
        row = json.loads(reply.read(length))
        assert reply.read(row["length"]) == bytes([row["step"]])
        return row["step"]

    def connect():
        return closing(HTTPConnection(*console.http.server_address, timeout=5))

    for step in range(10, 20):
        post(step)
    with connect() as a, connect() as b:
        a.request("GET", "/frames")
        with a.getresponse() as first:
            assert read(first) == 19
            with console.cv:
                for step in range(20, 25):
                    post(step)
            b.request("GET", "/frames")
            with b.getresponse() as second:
                assert read(second) == 24
                assert [read(first) for _ in range(5)] == list(range(20, 25))
                with console.cv:
                    for step in range(25, 36):
                        post(step)
                # An overrun is visible in the step numbers. Neither client
                # may block publishing or cause an unbounded image backlog.
                assert len(console.frames) == 8
                for response in (first, second):
                    assert [read(response) for _ in range(8)] == list(range(28, 36))


@pytest.fixture
def gallery(tmp_path, monkeypatch):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "index.html").write_bytes(b"gallery")
    (docs / "clip.mp4").write_bytes(b"0123456789")
    (docs / "clip.vtt").write_bytes(b"WEBVTT")
    (docs / "trace.json.gz").write_bytes(b"trace")
    (docs / "empty.mp4").touch()
    secret = tmp_path / "private.txt"
    secret.write_bytes(b"outside the recording folder")
    (docs / "link").symlink_to(secret)
    monkeypatch.setattr(preview, "DOCS", docs)
    with ThreadingHTTPServer(("127.0.0.1", 0), preview.Gallery) as server:
        thread = threading.Thread(target=server.serve_forever, args=(0.02,))
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join()


@pytest.mark.parametrize(
    "interval,expected,content",
    [
        ("0-0", "0-0", b"0"),
        ("3-6", "3-6", b"3456"),
        ("7-", "7-9", b"789"),
        ("8-999", "8-9", b"89"),
        ("-4", "6-9", b"6789"),
        ("-99", "0-9", b"0123456789"),
    ],
)
def test_seeking_with_get_and_head(gallery, interval, expected, content):
    for method in ("GET", "HEAD"):
        status, headers, body = request(
            gallery,
            "/clip.mp4?cache=1",
            method=method,
            headers={"Range": f"bytes={interval}"},
        )
        assert status == 206 and headers["Content-Type"] == "video/mp4"
        assert headers["Accept-Ranges"] == "bytes"
        assert headers["Content-Range"] == f"bytes {expected}/10"
        assert headers["Content-Length"] == str(len(content))
        assert body == (content if method == "GET" else b"")


def test_unsatisfiable_and_unsupported_ranges(gallery):
    for path, interval, size in (
        ("/clip.mp4", "10-", 10),
        ("/clip.mp4", "4-2", 10),
        ("/clip.mp4", "-0", 10),
        ("/empty.mp4", "0-", 0),
    ):
        status, headers, body = request(
            gallery, path, headers={"Range": f"bytes={interval}"}
        )
        assert status == 416 and not body
        assert headers["Content-Range"] == f"bytes */{size}"
    for spec in ("bytes=1-2,5-7", "invalid"):
        status, headers, body = request(gallery, "/clip.mp4", headers={"Range": spec})
        assert status == 200 and body == b"0123456789"
        assert "Content-Range" not in headers


def test_gallery_serves_only_files_inside_docs(gallery):
    assert request(gallery, "/")[2] == b"gallery"
    for path, mime in (
        ("/clip.vtt", "text/vtt"),
        ("/trace.json.gz", "application/gzip"),
    ):
        status, headers, _ = request(gallery, path)
        assert status == 200 and headers["Content-Type"] == mime
        assert headers["X-Content-Type-Options"] == "nosniff"
    for path in ("/../private.txt", "/%2e%2e%2fprivate.txt", "/link", "/%00", "/."):
        status, _, body = request(gallery, path)
        assert status in (400, 404) and b"outside the recording folder" not in body
