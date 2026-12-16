"""CPU-only Chat Completions contract tests over an ephemeral loopback listener."""

from __future__ import annotations

import base64
import http.client
import json
import os
import socket
import unittest
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Lock, Thread
from unittest.mock import patch

from PIL import Image

from streamrua.bench.serve import ModelServer
from streamrua.bench.sse import SSE

_HOST = "127.0.0.1"
_MODEL = "test-model"
_KEY = "example-16-bytes-or-more"
_AUTH = "Bearer " + _KEY
_CHAT = "/v1/chat/completions"
_PROMPT = "请选择一个物体。\nKeep the newline."
_PARTS = ("第一段\n", "second line")
_SECRET = "private-engine-trace-73489"
_WAIT = 6


class FakeEngine:
    """A synchronous generator with controllable delays and observable cancellation."""

    def __init__(self):
        self.limit = 256
        self.turn = {}
        self.calls = []
        self.entered = Event()
        self.cancelled = Event()
        self.release = Event()
        self.overlap = Event()
        self._busy = Lock()

    def stream(self, prompt: str, image: Path, cancel: Event):
        if not self._busy.acquire(blocking=False):
            self.overlap.set()
            raise RuntimeError("Concurrent use of one engine")
        try:
            self.turn = {}
            with Image.open(image) as im:
                pixels = im.convert("RGB").tobytes()
            self.calls.append((prompt, pixels, self.limit))
            self.entered.set()
            if prompt == "pause" and not self.release.wait(_WAIT):
                raise RuntimeError("Test gate was never released")
            if prompt in ("stall", "stall-after-delta"):
                if prompt == "stall-after-delta":
                    yield "started"
                # No more deltas. Cancellation must reach the running generator.
                if cancel.wait(_WAIT):
                    self.cancelled.set()
                return
            if prompt in ("error", "error-after-delta"):
                if prompt == "error-after-delta":
                    yield "partial"
                encoded = base64.b64encode(image.read_bytes()).decode("ascii")
                raise RuntimeError(f"{_SECRET} {_KEY} data:image/png;base64,{encoded}")
            yield from _PARTS[: self.limit]
            if prompt == "no-metadata":
                return
            self.turn = {
                "finish_reason": "length" if self.limit == 1 else "eos",
                "ids": [123, 456][: self.limit],
                "tokens_in": 12,
            }
        finally:
            self._busy.release()

    def close(self):
        self.release.set()


class ServeTests(unittest.TestCase):
    def setUp(self):
        self._restrict_network()
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.image = Path(tmp.name) / "input.png"
        with Image.new("RGB", (48, 32), (14, 120, 233)) as image:
            image.putpixel((3, 7), (255, 0, 120))
            image.save(self.image)
            self.pixels = image.tobytes()
        png = self.image.read_bytes()
        self.secrets = (
            _KEY.encode(),
            _SECRET.encode(),
            b"Traceback (most recent call last)",
            png,
            base64.b64encode(png),
        )
        self.engine = FakeEngine()
        self.addCleanup(self.engine.close)
        server = ModelServer((_HOST, 0), self.engine, _MODEL, key=_KEY, timeout=2.0)
        self.addCleanup(server.server_close)
        self.port = server.server_address[1]
        worker = Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )
        worker.start()
        self.addCleanup(worker.join, _WAIT)
        self.addCleanup(server.shutdown)
        self.addCleanup(self.engine.release.set)
        # Never inherit a real provider URL or API credentials.
        with patch.object(
            os,
            "environ",
            {
                "STREAMRUA_BASE_URL": f"http://{_HOST}:{self.port}/v1",
                "STREAMRUA_API_KEY": _KEY,
            },
        ):
            self.sse = SSE(_MODEL, timeout=_WAIT)
        self.addCleanup(self.sse.close)

    def _restrict_network(self):
        attempts = []
        resolve = socket.getaddrinfo
        connect = socket.socket.connect

        def check(host, port):
            if (host, port) != (_HOST, self.port):
                attempts.append((host, port))
                raise OSError("External address blocked in loopback test")

        def local_only(host, port, *args, **kwargs):
            check(host, port)
            return resolve(host, port, *args, **kwargs)

        def local_connect(sock, address):
            check(*address[:2])
            return connect(sock, address)

        for target, name, replacement in (
            (socket, "getaddrinfo", local_only),
            (socket.socket, "connect", local_connect),
        ):
            guard = patch.object(target, name, replacement)
            guard.start()
            self.addCleanup(guard.stop)
        self.addCleanup(self.assertEqual, attempts, [])

    def _body(self, prompt=_PROMPT, **options):
        payload = json.loads(self.sse._body(prompt, self.image))
        payload.pop("stream")
        payload.update(options)
        return payload

    def _request(self, path=_CHAT, body=None, *, auth=_AUTH):
        headers = {"Connection": "close"}
        if auth is not None:
            headers["Authorization"] = auth
        data = None
        if body is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(body).encode()
        with closing(
            http.client.HTTPConnection(_HOST, self.port, timeout=_WAIT)
        ) as client:
            client.request("GET" if body is None else "POST", path, data, headers)
            with client.getresponse() as response:
                raw = response.read()
                public = response.reason.encode() + response.headers.as_bytes() + raw
                self.assertFalse(
                    any(s in public for s in self.secrets), "Private data in reply"
                )
                return response.status, response.headers.get_content_type(), raw

    def _completion(self, prompt=_PROMPT, **options):
        status, mime, raw = self._request(body=self._body(prompt, **options))
        self.assertEqual(status, 200)
        self.assertEqual(mime, "application/json")
        return json.loads(raw)["choices"][0]

    def test_health_and_authenticated_model_listing(self):
        self.assertEqual(self._request("/health", auth=None)[0], 200)
        status, _, body = self._request("/v1/models")
        self.assertEqual(status, 200)
        self.assertIn(_MODEL, {item["id"] for item in json.loads(body)["data"]})
        self.assertFalse(self.engine.calls)

    def test_missing_invalid_or_non_bearer_auth(self):
        for auth in (None, _AUTH + "-wrong", "Basic " + _KEY):
            for path, body in (("/v1/models", None), (_CHAT, self._body())):
                with self.subTest(path=path, auth=auth):
                    status, _, _ = self._request(path, body, auth=auth)
                    self.assertIn(status, (401, 403))
        self.assertFalse(self.engine.calls)

    def test_reject_wrong_model_and_remote_image_before_inference(self):
        remote = self._body()
        parts = remote["messages"][0]["content"]
        ref = next(p["image_url"] for p in parts if p["type"] == "image_url")
        ref["url"] = "https://example.invalid/private.png"
        for name, body in (("image", remote), ("model", self._body(model="unknown"))):
            with self.subTest(name=name):
                status, _, _ = self._request(body=body)
                self.assertTrue(400 <= status < 500)
        self.assertFalse(self.engine.calls)

    def test_existing_sse_client_and_image_round_trip(self):
        text = "".join(self.sse.stream(_PROMPT, self.image, Event()))
        self.assertEqual(text, "".join(_PARTS))
        self.assertEqual(self.sse.turn["status"], "completed")
        (call,) = self.engine.calls
        self.assertEqual(call, (_PROMPT, self.pixels, 256))

    def test_stream_is_chat_chunks_and_done(self):
        status, mime, raw = self._request(body=self._body(stream=True))
        self.assertEqual(status, 200)
        self.assertEqual(mime, "text/event-stream")
        data = [
            line[5:].strip() for line in raw.splitlines() if line.startswith(b"data:")
        ]
        self.assertEqual(data[-1:], [b"[DONE]"])
        chunks = [json.loads(line) for line in data[:-1]]
        choices = []
        for chunk in chunks:
            self.assertEqual(chunk["object"], "chat.completion.chunk")
            self.assertEqual(chunk["model"], _MODEL)
            choices.extend(chunk["choices"])
        text = "".join(
            (choice.get("delta") or {}).get("content") or "" for choice in choices
        )
        self.assertEqual(text, "".join(_PARTS))
        self.assertIn("stop", [choice.get("finish_reason") for choice in choices])

    def test_nonstream_default_and_request_scoped_limit(self):
        limited = self._completion(stream=False, max_tokens=1)
        self.assertEqual(limited["message"]["content"], _PARTS[0])
        self.assertEqual(limited["finish_reason"], "length")
        normal = self._completion()
        self.assertEqual(normal["message"]["role"], "assistant")
        self.assertEqual(normal["message"]["content"], "".join(_PARTS))
        self.assertEqual(normal["finish_reason"], "stop")
        self.assertEqual([call[2] for call in self.engine.calls], [1, 256])

    def test_completion_without_optional_engine_metadata(self):
        choice = self._completion("no-metadata")
        self.assertEqual(choice["message"]["content"], "".join(_PARTS))
        self.assertEqual(choice["finish_reason"], "stop")

    def test_client_disconnect_cancels_then_allows_next_request(self):
        with closing(
            self.sse.stream("stall-after-delta", self.image, Event())
        ) as stream:
            self.assertTrue(next(stream))
            self.assertFalse(self.engine.cancelled.is_set())
        # Less than the server deadline, so a timeout cannot pass for disconnect.
        self.assertTrue(self.engine.cancelled.wait(1.5))
        self.assertEqual(
            "".join(self.sse.stream(_PROMPT, self.image, Event())), "".join(_PARTS)
        )
        self.assertFalse(self.engine.overlap.is_set())

    def test_timeout_cancels_a_silent_engine_and_recovers(self):
        status, _, _ = self._request(body=self._body("stall"))
        self.assertTrue(400 <= status < 600)
        self.assertTrue(self.engine.cancelled.wait(1))
        self.assertEqual(self._completion()["finish_reason"], "stop")

    def test_stream_timeout_does_not_complete_partial_text(self):
        with closing(
            self.sse.stream("stall-after-delta", self.image, Event())
        ) as stream:
            self.assertTrue(next(stream))
            with self.assertRaises(RuntimeError):
                list(stream)
        self.assertTrue(self.engine.cancelled.wait(1))
        self.assertEqual(self._completion()["finish_reason"], "stop")

    def test_engine_errors_are_redacted_and_do_not_poison_next_turn(self):
        status, _, _ = self._request(body=self._body("error", max_tokens=1))
        self.assertTrue(500 <= status < 600)
        # Check the raw reply for leaks, then check what the real client accepts.
        status, _, _ = self._request(body=self._body("error-after-delta", stream=True))
        self.assertTrue(status == 200 or 500 <= status < 600)
        with self.assertRaises(RuntimeError):
            list(self.sse.stream("error-after-delta", self.image, Event()))
        self.assertEqual(self._completion()["message"]["content"], "".join(_PARTS))

    def test_burst_queues_serially_and_rejects_excess_work(self):
        # Hold one turn open. Check admission without prescribing queue order or depth.
        prompts = [f"queued-{i}" for i in range(6)]
        with ThreadPoolExecutor(len(prompts) + 1) as pool:
            first = pool.submit(self._completion, "pause")
            try:
                self.assertTrue(self.engine.entered.wait(_WAIT))
                requests = {
                    pool.submit(self._request, body=self._body(p)): p for p in prompts
                }
                ready, _ = wait(requests, timeout=_WAIT, return_when=FIRST_COMPLETED)
                self.assertTrue(ready)
                for future in ready:
                    self.assertIn(future.result()[0], (429, 503))
            finally:
                self.engine.release.set()
            self.assertEqual(first.result(timeout=_WAIT)["finish_reason"], "stop")
            accepted = []
            for future, prompt in requests.items():
                status, _, body = future.result(timeout=_WAIT)
                if status == 200:
                    self.assertEqual(
                        json.loads(body)["choices"][0]["finish_reason"], "stop"
                    )
                    accepted.append(prompt)
                else:
                    self.assertIn(status, (429, 503))
        self.assertTrue(accepted)
        self.assertFalse(self.engine.overlap.is_set())
        self.assertCountEqual(
            [call[0] for call in self.engine.calls], ["pause", *accepted]
        )
