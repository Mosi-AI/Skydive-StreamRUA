"""Opt-in, tool-free Chat Completions transport for streaming vision policies.

One stateless multimodal request at a time per lane. The scheduler reconstructs
the prompt and both views after each turn. No API keys or server URLs in traces.
"""

from __future__ import annotations

import base64
import http.client
import json
import os
import socket
import threading
from functools import partial
from urllib.parse import urlsplit


def backend(url):
    target = urlsplit(url)
    if (
        target.scheme not in {"http", "https"}
        or not target.hostname
        or target.username is not None
        or target.password is not None
        or target.query
        or target.fragment
    ):
        raise ValueError("Expected an HTTP(S) API base without credentials or query")
    if target.scheme == "http" and target.hostname not in {
        "127.0.0.1",
        "::1",
        "localhost",
    }:
        raise ValueError("Use HTTPS for remote image and voice-derived data")
    return partial(Chat, target)


def packets(stream):
    """Only yield complete SSE events. Handle multi-line data and proxy keepalives."""
    body = []
    length = 0
    while True:
        line = stream.readline(1_048_577)
        if not line:
            raise ValueError("Stream closed before [DONE]")
        length += len(line)
        if length > 1_048_576:
            raise ValueError("Oversized API event")
        if line.startswith(b"data:"):
            body.append(line[5:].strip())
        elif line in (b"\n", b"\r\n"):
            length = 0
            if not body:
                continue
            data = b"\n".join(body)
            body.clear()
            if data == b"[DONE]":
                return
            obj = json.loads(data)
            if "error" in obj:
                raise RuntimeError("Vision service reported an error")
            yield obj


class Chat:
    def __init__(self, target, *, model, timeout, **options):
        self.target = target
        self.model = model
        self.timeout = timeout
        self.metadata = {"provider": "chat", "model": model, "context": "explicit"}
        self.lock = threading.Lock()
        self.connection = None
        self.first_image = None

    def prepare_request(self, seq, resume_seq):
        if resume_seq is not None:
            raise ValueError("Stateless endpoint requires restored history")
        self.turn = {"resume": False, "image_sent": True}

    def wake(self):
        # Interrupt a socket read. The inference worker owns cleanup.
        with self.lock:
            sock = self.connection.sock if self.connection else None
        if sock:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def close(self):
        self.wake()

    def stream(self, prompt, image, cancel):
        target = self.target
        if image is None:
            raise ValueError("Expected RGB input")
        inputs = [{"type": "text", "text": prompt}]
        for picture in (self.first_image, image):
            if picture is not None:
                data = base64.b64encode(picture.read_bytes()).decode("ascii")
                inputs.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64," + data},
                    }
                )
        body = json.dumps(
            {
                "model": self.model,
                "messages": [{"role": "user", "content": inputs}],
                "stream": True,
            }
        ).encode("utf8")
        headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
        token = os.environ.get("STREAMRUA_API_KEY")
        if token:
            headers["Authorization"] = "Bearer " + token
        cls = (
            http.client.HTTPSConnection
            if target.scheme == "https"
            else http.client.HTTPConnection
        )
        conn = cls(target.hostname, target.port, timeout=self.timeout)
        with self.lock:
            self.connection = conn
        try:
            if cancel.is_set():
                return
            conn.request(
                "POST", target.path.rstrip("/") + "/chat/completions", body, headers
            )
            with conn.getresponse() as response:
                if response.status != 200:
                    raise RuntimeError(f"Vision service HTTP {response.status}")
                for event in packets(response):
                    if cancel.is_set():
                        return
                    if isinstance(event.get("model"), str):
                        self.turn["server_model"] = event["model"]
                    for row in event.get("choices", []):
                        if row.get("index", 0) != 0:
                            raise ValueError("Unexpected second policy choice")
                        delta = row["delta"]
                        if delta.get("tool_calls") or delta.get("function_call"):
                            raise ValueError("Expected text-only motion lines")
                        if delta.get("content"):
                            yield delta["content"]
                        if row.get("finish_reason") not in (None, "stop"):
                            raise ValueError("Model stream was truncated")
        except (OSError, http.client.HTTPException, ValueError):
            if not cancel.is_set():
                raise
        finally:
            with self.lock:
                self.connection = None
            conn.close()
