"""Offline contract tests. Every socket goes to a loopback mock, never a model."""

from __future__ import annotations

import base64
import http.client
import json
import os
import socket
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from http.server import BaseHTTPRequestHandler
from socketserver import ThreadingTCPServer
from threading import Event, Thread

import pytest

from streamrua.bench.sse import SSE

PNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
PROMPT = "观测\nmock-private-prompt"
CHAT = b'data: {"choices":[{"delta":{"content":"MOVE "}}]}\n\n'
DONE = b"data: [DONE]\n\n"


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    # Replace the mapping wholesale. Never load, copy or restore individual real keys.
    env = {
        "OPENAI_BASE_URL": "http://invalid.invalid/v1",
        "HTTPS_PROXY": "http://invalid.invalid",
    }
    monkeypatch.setattr(os, "environ", env)
    original = socket.getaddrinfo
    attempted = []

    def local_only(host, *args, **kwargs):
        if host != "127.0.0.1":
            attempted.append(host)
            raise OSError("Offline test blocked a non-loopback address")
        return original(host, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", local_only)
    yield env
    assert not attempted


@pytest.fixture
def image(tmp_path):
    path = tmp_path / "mock-private-image.png"
    path.write_bytes(base64.b64decode(PNG))
    return path


class MockHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self):
        self.server.requests.append((self.path, self.headers, None))
        self.respond(DONE)

    def do_POST(self):
        self.close_connection = True
        body = self.rfile.read(int(self.headers["Content-Length"]))
        self.server.requests.append((self.path, self.headers, json.loads(body)))
        self.server.reply(self)

    def headers_for(self, status=200, mime="text/event-stream; charset=utf-8", **extra):
        self.send_response_only(status, "mock-private-reason")
        self.send_header("Content-Type", mime)
        self.send_header("Connection", "close")
        for name, value in extra.items():
            self.send_header(name, value)
        self.end_headers()

    def respond(self, body, **kwargs):
        self.headers_for(**kwargs)
        self.wfile.write(body)

    def wait_for_disconnect(self):
        self.connection.settimeout(4)
        try:
            if not self.connection.recv(1):
                self.server.disconnected.set()
        except ConnectionResetError:
            self.server.disconnected.set()


@pytest.fixture
def stub(offline, monkeypatch):
    with ThreadingTCPServer(("127.0.0.1", 0), MockHandler) as server:
        server.requests = []
        server.tls_targets = []
        server.disconnected = Event()
        server.reply = lambda h: h.respond(CHAT + DONE)
        offline["STREAMRUA_BASE_URL"] = (
            f"http://127.0.0.1:{server.server_address[1]}/v1/"
        )

        def mock_tls(host, port, *, timeout):
            # Check the selected HTTPS destination while using plain local TCP for the test.
            server.tls_targets.append((host, port))
            return http.client.HTTPConnection(*server.server_address, timeout=timeout)

        monkeypatch.setattr(http.client, "HTTPSConnection", mock_tls)
        thread = Thread(target=server.serve_forever, args=(0.01,))
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join()


def test_configuration_is_explicit_and_separate(offline):
    with pytest.raises(TypeError):
        SSE()
    for model in ("", None, " ", "test\nmodel"):
        with pytest.raises(ValueError, match="model"):
            SSE(model)
    for timeout in (0, -1, True, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="timeout"):
            SSE("qwen", timeout=timeout)
    with pytest.raises(ValueError, match="chat or responses"):
        SSE("qwen", api="codex")
    offline["STREAMRUA_API_KEY"] = "mock-private-chat"
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        SSE("gpt-6.3-astra", api="responses", api_key="ignored")
    offline["OPENAI_API_KEY"] = "mock-private-openai"
    with pytest.raises(ValueError, match="STREAMRUA_BASE_URL"):
        SSE("qwen", base_url="http://127.0.0.1/v1")
    for api, key in (("chat", "STREAMRUA_API_KEY"), ("responses", "OPENAI_API_KEY")):
        offline["STREAMRUA_BASE_URL"] = "http://localhost:8000/v1"
        offline[key] = "mock-private\r\nX-Injected: 1"
        with pytest.raises(ValueError, match=key) as caught:
            SSE("model", api=api)
        assert "mock-private" not in str(caught.value)


@pytest.mark.parametrize(
    "base",
    [
        "127.0.0.1:8000/v1",
        "ftp://localhost/v1",
        "http:///v1",
        "http://localhost.invalid/v1",
        "http://0.0.0.0/v1",
        "http://[::1]suffix/v1",
        "https://localhost:/v1",
        "https://mock-private@localhost/v1",
        "https://localhost/v1?key=mock-private",
        "https://localhost/v1#mock-private",
        "https://localhost/v1?",
        "https://localhost:0/v1",
        "https://localhost:65536/v1",
        "https://host:xyz/v1",
        "https://[::1/v1",
        "https://host/../v1",
        "https://host//v1",
        "https://host/%2e/v1",
        "https://host/v1/chat/completions",
        "https://host\\mock-private/v1",
        "https://host\n/v1",
        "https://bad host/v1",
        "https://.invalid/v1",
    ],
)
def test_invalid_chat_base_never_echoed(offline, base):
    offline["STREAMRUA_BASE_URL"] = base
    with pytest.raises(ValueError, match="STREAMRUA_BASE_URL") as caught:
        SSE("gemma")
    assert base not in str(caught.value) and "mock-private" not in str(caught.value)


@pytest.mark.parametrize("api", ["chat", "responses"])
def test_chunked_mock_yields_before_completion(stub, offline, image, api):
    offline.update(
        STREAMRUA_API_KEY="mock-private-chat", OPENAI_API_KEY="mock-private-openai"
    )
    if api == "chat":
        offline["STREAMRUA_BASE_URL"] = "https://mock.invalid/compatible-mode/v1/"
        model = "org/Qwen-VL"
        first = 'data: {"choices":\r\ndata: [{"delta":{"content":"  换"}}]}\r\n\r\n'
        last = (
            b'data: {"choices":[{"delta":{"reasoning_content":"hidden"}}]}\n\n'
            b'data: {"choices":[{"delta":{"content":"\\r\\nEND "}}]}\n\n'
            b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
            b'data: {"choices":[],"usage":{"secret":"mock-private"}}\n\n' + DONE
        )
    else:
        offline["STREAMRUA_BASE_URL"] = "invalid mock-private"
        model = "gpt-6.3-astra"
        first = 'event: response.output_text.delta\r\ndata: {"delta":"  换"}\r\n\r\n'
        last = (
            b'data: {"type":"response.reasoning_text.delta","delta":"hidden"}\n\n'
            b'data: {"type":"response.output_text.delta","delta":"\\r\\nEND "}\n\n'
            b'data: {"type":"response.output_text.done","text":"do not duplicate"}\n\n'
            b'data: {"type":"response.completed","response":{"id":"mock-private"}}\n\n'
        )
    release = Event()

    def reply(h):
        def chunk(data):
            return b"%x\r\n" % len(data) + data + b"\r\n"

        h.headers_for(**{"Transfer-Encoding": "chunked"})
        start = ("\ufeff: keep-alive\r\n\r\n" + first).encode()
        cut = start.index("换".encode()) + 1
        h.wfile.write(chunk(start[:cut]) + chunk(start[cut:]))
        if release.wait(4):
            h.wfile.write(chunk(last) + b"0\r\n\r\n")

    stub.reply = reply
    with closing(
        SSE(model, api=api, timeout=5, scratch=image.parent, base_url="ignored")
    ) as engine:
        assert engine.metadata == {"provider": api, "model": model}
        assert engine.turn == {}
        stream = engine.stream(PROMPT, image, Event())
        with ThreadPoolExecutor(1) as pool:
            try:
                assert pool.submit(next, stream).result(timeout=2) == "  换"
                assert engine.turn["status"] == "running"
                assert engine.turn["deltas"] == 1
            finally:
                release.set()
        assert list(stream) == ["\r\nEND "]
        turn = engine.turn
        assert turn["status"] == "completed" and turn["http_status"] == 200
        assert turn["deltas"] == 2 and turn["chars"] == len("  换\r\nEND ")
        assert 0 <= turn["first_delta_ms"] <= turn["elapsed_ms"]
        assert "mock-private" not in json.dumps(
            [engine.metadata, turn], allow_nan=False
        )
    ((path, headers, body),) = stub.requests
    assert (
        headers["Accept"] == "text/event-stream"
        and headers["Content-Type"] == "application/json"
    )
    url = "data:image/png;base64," + PNG
    assert body["model"] == model and body["stream"] is True
    if api == "chat":
        assert stub.tls_targets == [("mock.invalid", 443)]
        assert path == "/compatible-mode/v1/chat/completions"
        assert headers["Authorization"] == "Bearer mock-private-chat"
        assert body["messages"] == [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": PROMPT},
                    {"type": "image_url", "image_url": {"url": url}},
                ],
            }
        ]
    else:
        assert stub.tls_targets == [("api.openai.com", 443)]
        assert path == "/v1/responses" and body["store"] is False
        assert headers["Authorization"] == "Bearer mock-private-openai"
        assert body["input"] == [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": PROMPT},
                    {"type": "input_image", "image_url": url},
                ],
            }
        ]
    assert "mock-private" not in json.dumps(body).replace("mock-private-prompt", "")


def test_local_chat_no_auth_no_fallback_and_pre_cancel(stub, offline, image):
    offline["OPENAI_API_KEY"] = "mock-private-openai"
    engine = SSE("InternVL", api_key="ignored")
    cancelled = Event()
    cancelled.set()
    assert list(engine.stream(PROMPT, image.with_suffix(".missing"), cancelled)) == []
    assert engine.turn["status"] == "interrupted" and not stub.requests
    assert list(engine.stream(PROMPT, image, Event())) == ["MOVE "]
    ((path, headers, _),) = stub.requests
    assert path == "/v1/chat/completions" and "Authorization" not in headers
    assert not stub.tls_targets
    engine.close()
    engine.close()
    with pytest.raises(RuntimeError, match="closed"):
        list(engine.stream(PROMPT, image, Event()))


@pytest.mark.parametrize("suffix,port", [("", 80), (":8000", 8000)])
def test_ipv6_loopback_authority(stub, offline, image, monkeypatch, suffix, port):
    # Route to our ephemeral IPv4 port even on hosts with IPv6 disabled.
    addresses = []
    connect = socket.create_connection

    def connect_stub(address, *args, **kwargs):
        addresses.append(address)
        return connect(stub.server_address, *args, **kwargs)

    monkeypatch.setattr(socket, "create_connection", connect_stub)
    offline["STREAMRUA_BASE_URL"] = f"http://[::1]{suffix}/v1"
    with closing(SSE("model")) as engine:
        assert list(engine.stream(PROMPT, image, Event())) == ["MOVE "]
    assert addresses == [("::1", port)]
    assert stub.requests[0][1]["Host"] == "[::1]" + suffix


def test_invalid_observations_never_sent(stub, image):
    with closing(SSE("model")) as engine:
        image.write_bytes(b"mock-private")
        for path in (image, image.with_suffix(".missing")):
            with pytest.raises(RuntimeError, match="PNG") as caught:
                list(engine.stream(PROMPT, path, Event()))
            assert "mock-private" not in "".join(
                traceback.format_exception(caught.value)
            )
            assert engine.turn["status"] == "failed"
    assert not stub.requests


def test_cancel_during_connect_cannot_send_late_post(stub, image, monkeypatch):
    started, release, closed, cancel = Event(), Event(), Event(), Event()
    connect = http.client.HTTPConnection.connect
    close = http.client.HTTPConnection.close

    def slow_connect(conn):
        started.set()
        if release.wait(4):
            connect(conn)

    def record_close(conn):
        close(conn)
        closed.set()

    monkeypatch.setattr(http.client.HTTPConnection, "connect", slow_connect)
    monkeypatch.setattr(http.client.HTTPConnection, "close", record_close)
    with closing(SSE("model", timeout=10)) as engine, ThreadPoolExecutor(1) as pool:
        pending = pool.submit(list, engine.stream(PROMPT, image, cancel))
        try:
            assert started.wait(2)
            cancel.set()
            assert pending.result(timeout=1) == []
            assert engine.turn["status"] == "interrupted"
        finally:
            release.set()
        assert closed.wait(2)
        assert not stub.requests


@pytest.mark.parametrize(
    "phase", ["headers", "partial", "after_delta", "responses", "close"]
)
def test_abort_silent_socket_while_reader_blocked(stub, offline, image, phase):
    waiting, cancel = Event(), Event()
    offline["OPENAI_API_KEY"] = "mock-private"
    api = "responses" if phase == "responses" else "chat"

    def hang(h):
        if phase != "headers":
            h.respond(CHAT if phase == "after_delta" else b'data: {"choices":')
        waiting.set()
        h.wait_for_disconnect()

    stub.reply = hang
    with (
        closing(SSE("model", api=api, timeout=10)) as engine,
        ThreadPoolExecutor(1) as pool,
    ):
        stream = engine.stream(PROMPT, image, cancel)
        if phase == "after_delta":
            assert next(stream) == "MOVE "
        pending = pool.submit(list, stream)
        assert waiting.wait(2)
        if phase == "close":
            engine.close()
        else:
            cancel.set()
        assert pending.result(timeout=1) == []
        assert stub.disconnected.wait(1)
        assert engine.turn["status"] == "interrupted"
        assert engine.turn["deltas"] == int(phase == "after_delta")
        if phase not in ("close", "responses"):
            stub.reply = lambda h: h.respond(CHAT + DONE)
            assert list(engine.stream(PROMPT, image, Event())) == ["MOVE "]
            assert engine.turn["status"] == "completed" and engine.turn["deltas"] == 1


def test_cancel_with_suspended_iterator_discards_buffered_delta(stub, image):
    def hang(h):
        h.respond(CHAT * 2)
        h.wait_for_disconnect()

    stub.reply = hang
    cancel = Event()
    with closing(SSE("qwen")) as engine:
        stream = engine.stream(PROMPT, image, cancel)
        assert next(stream) == "MOVE "
        cancel.set()
        assert stub.disconnected.wait(1)
        assert list(stream) == [] and engine.turn["status"] == "interrupted"


def test_closing_iterator_aborts_turn_and_releases_provider(stub, image):
    def hang(h):
        h.respond(CHAT)
        h.wait_for_disconnect()

    stub.reply = hang
    with closing(SSE("qwen")) as engine:
        stream = engine.stream(PROMPT, image, Event())
        assert next(stream) == "MOVE "
        with pytest.raises(RuntimeError, match="already streaming"):
            next(engine.stream(PROMPT, image, Event()))
        stream.close()
        assert stub.disconnected.wait(1)
        assert engine.turn["status"] == "interrupted"
        stub.reply = lambda h: h.respond(CHAT + DONE)
        assert list(engine.stream(PROMPT, image, Event())) == ["MOVE "]


def test_transport_failure_redacted_even_in_debug_mode(
    stub, offline, image, monkeypatch, capsys
):
    monkeypatch.setattr(http.client.HTTPConnection, "debuglevel", 1)
    offline["STREAMRUA_API_KEY"] = "mock-private"
    stub.reply = lambda h: h.wfile.write(b"mock-private malformed status\r\n\r\n")
    with closing(SSE("model")) as engine:
        with pytest.raises(RuntimeError) as caught:
            list(engine.stream(PROMPT, image, Event()))
        assert "mock-private" not in "".join(traceback.format_exception(caught.value))
        assert "mock-private" not in str(capsys.readouterr())
        assert engine.turn["status"] == "failed"


def test_timeout_is_total_even_with_heartbeats(stub, image):
    def trickle(h):
        h.headers_for()
        for _ in range(150):
            try:
                h.wfile.write(b": ping\n\n")
            except OSError:
                return
            time.sleep(0.02)

    stub.reply = trickle
    with closing(SSE("qwen", timeout=0.25)) as engine:
        with pytest.raises(TimeoutError, match="timed out"):
            list(engine.stream(PROMPT, image, Event()))
        assert engine.turn["status"] == "timeout" and engine.turn["elapsed_ms"] < 1500


@pytest.mark.parametrize(
    "api,status,mime,body",
    [
        ("chat", 307, "text/plain", b"mock-private"),
        ("responses", 302, "text/plain", b"mock-private"),
        ("chat", 401, "application/json", b'{"message":"mock-private"}'),
        ("chat", 200, "application/json", CHAT + DONE),
        (
            "chat",
            200,
            "text/event-stream",
            b'event: error\ndata: {"message":"mock-private"}\n\n' + DONE,
        ),
        (
            "chat",
            200,
            "text/event-stream",
            b'data: {"error":{"message":"mock-private"}}\n\n' + DONE,
        ),
        ("chat", 200, "text/event-stream", b"data: mock-private\n\n"),
        ("chat", 200, "text/event-stream", b"data: \xffmock-private\n\n"),
        ("chat", 200, "text/event-stream", CHAT),
        ("chat", 200, "text/event-stream", DONE),
        (
            "chat",
            200,
            "text/event-stream",
            CHAT + b'data: {"choices":[{"finish_reason":"length"}]}\n\n' + DONE,
        ),
        (
            "responses",
            200,
            "text/event-stream",
            b'data: {"type":"response.failed","error":"mock-private"}\n\n',
        ),
        (
            "responses",
            200,
            "text/event-stream",
            b'data: {"type":"response.incomplete"}\n\n',
        ),
        (
            "responses",
            200,
            "text/event-stream",
            b'data: {"type":"response.output_text.delta","delta":"x"}\n\n',
        ),
    ],
)
def test_no_redirect_retry_or_error_leak(stub, offline, image, api, status, mime, body):
    offline.update(
        OPENAI_API_KEY="mock-private-openai", STREAMRUA_API_KEY="mock-private-chat"
    )
    location = offline["STREAMRUA_BASE_URL"] + "mock-private-redirect"
    stub.reply = lambda h: h.respond(body, status=status, mime=mime, Location=location)
    with closing(SSE("model", api=api)) as engine:
        with pytest.raises(RuntimeError) as caught:
            list(engine.stream(PROMPT, image, Event()))
        assert len(stub.requests) == 1
        assert (
            engine.turn["status"] == "failed" and engine.turn["http_status"] == status
        )
        assert "mock-private" not in "".join(traceback.format_exception(caught.value))
        assert "mock-private" not in json.dumps(
            [engine.metadata, engine.turn], allow_nan=False
        )
