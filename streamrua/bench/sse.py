"""One simulation observation per streaming HTTP request. No SDK or proxy discovery."""

from __future__ import annotations

import base64
import http.client
import io
import ipaddress
import json
import os
import re
import socket
import threading
import time
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from urllib.parse import urlsplit

_POLL = 0.02
_MAX_EVENT = 1 << 20


class _Failure(RuntimeError):
    """Only fixed, locally authored messages may cross the provider boundary."""


def _chat_url():
    base = os.environ.get("STREAMRUA_BASE_URL", "")
    if not base:
        raise ValueError("STREAMRUA_BASE_URL is required for chat")
    try:
        # Check before urlsplit, which can silently remove control characters.
        if not re.fullmatch(r"[!-~]+", base) or any(c in base for c in "@?#%\\"):
            raise ValueError
        url = urlsplit(base)
        if url.scheme not in ("http", "https") or not url.hostname or url.port == 0:
            raise ValueError
        if not re.fullmatch(r"(?:/[\w~-][\w.~-]*)*/v1/?", url.path):
            raise ValueError
        host = url.hostname
        try:
            address = ipaddress.ip_address(host)
        except ValueError:
            if len(host) > 253 or re.fullmatch(r"[0-9.]+", host):
                raise ValueError
            if not all(
                re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", label)
                for label in host.split(".")
            ):
                raise ValueError
            local = host == "localhost"
        else:
            local = address.is_loopback
        authority = f"[{host}]" if ":" in host else host
        if url.port is not None:
            authority += f":{url.port}"
        if url.netloc.lower() != authority or (url.scheme == "http" and not local):
            raise ValueError
        # urlsplit removes IPv6 brackets. With port=None, http.client would
        # reinterpret the last component of an unbracketed address as a port.
        port = url.port or (443 if url.scheme == "https" else 80)
        return url.scheme, host, port, url.path.rstrip("/") + "/chat/completions"
    except ValueError:
        raise ValueError(
            "Invalid STREAMRUA_BASE_URL. Use HTTPS or loopback HTTP ending in /v1"
        ) from None


@contextmanager
def _connected(connection, stopped):
    """Keep cancellation live during connect, upload, response headers and body."""
    ready = threading.Event()
    done = threading.Event()

    def watch():
        try:
            with closing(connection):
                # DNS and TLS may block. A late connection never sends a request.
                if stopped():
                    return
                connection.connect()
                # getresponse() can detach the socket for Connection: close.
                wire = connection.sock
                ready.set()
                while not done.wait(_POLL):
                    if stopped():
                        wire.shutdown(socket.SHUT_RDWR)
                        break
        except Exception:  # noqa: BLE001 - keep endpoint details out of daemon errors
            # A thread traceback could include the endpoint. The caller sees
            # a closed socket and reports a fixed message or cancellation.
            return
        finally:
            ready.set()

    connection.set_debuglevel(0)
    connection.auto_open = False  # Never reconnect after a concurrent shutdown.
    worker = threading.Thread(target=watch, name="sse-connection", daemon=True)
    worker.start()
    try:
        while not ready.wait(_POLL):
            if stopped():
                raise _Failure("SSE connection interrupted")
        if stopped() or connection.sock is None:
            raise _Failure("SSE connection failed")
        yield
    finally:
        done.set()
        if ready.is_set():
            worker.join()


def _events(response):
    # TextIOWrapper uses HTTPResponse.read1, including for chunked transfers.
    # Universal newlines and incremental UTF-8 decoding span packet boundaries.
    with io.TextIOWrapper(response, encoding="utf-8-sig") as source:
        event, data, size = "", [], 0
        while line := source.readline(_MAX_EVENT + 1):
            size += len(line)
            if size > _MAX_EVENT:
                raise _Failure("SSE event too large")
            if line == "\n":
                if data:
                    yield event, "\n".join(data)
                event, data, size = "", [], 0
                continue
            field, _, value = line.removesuffix("\n").partition(":")
            if field == "data":
                data.append(value.removeprefix(" "))
            elif field == "event":
                event = value.removeprefix(" ")
    raise _Failure("SSE stream ended before completion")


def _deltas(response, api):
    errors = ("error", "response.failed", "response.incomplete")
    for event, raw in _events(response):
        if event in errors:
            raise _Failure("SSE provider error")
        if api == "chat" and raw.strip() == "[DONE]":
            return
        packet = json.loads(raw)
        if not isinstance(packet, dict):
            raise _Failure("Invalid SSE event")
        kind = packet.get("type", event)
        if packet.get("error") is not None or kind in errors:
            raise _Failure("SSE provider error")
        if api == "responses":
            if kind == "response.completed":
                result = packet.get("response", {})
                if result.get("status", "completed") != "completed" or result.get(
                    "error"
                ):
                    raise _Failure("Responses generation failed")
                return
            if kind != "response.output_text.delta":
                continue
            text = packet["delta"]
        else:
            choices = packet.get("choices", [])
            if not choices:  # Usage-only chunks.
                continue
            choice = choices[0]
            if choice.get("index", 0) != 0:
                continue
            if choice.get("finish_reason") not in (None, "stop"):
                raise _Failure("Chat generation did not finish normally")
            text = (choice.get("delta") or {}).get("content")
            if text is None:  # Role, reasoning and finish chunks.
                continue
        if not isinstance(text, str):
            raise _Failure("Invalid SSE text delta")
        if text:
            yield text


class SSE:
    """Sequential, interruptible Chat Completions or OpenAI Responses turns."""

    def __init__(self, model: str, *, api="chat", timeout=90, **kwargs):
        if not isinstance(model, str) or not model.strip() or not model.isprintable():
            raise ValueError("An explicit model name is required")
        if (
            type(timeout) not in (int, float)
            or not 0 < timeout <= threading.TIMEOUT_MAX
        ):
            raise ValueError("Expected a positive SSE timeout within platform limits")
        if api == "chat":
            self._endpoint = _chat_url()
            key_name = "STREAMRUA_API_KEY"
        elif api == "responses":
            self._endpoint = ("https", "api.openai.com", 443, "/v1/responses")
            key_name = "OPENAI_API_KEY"
        else:
            raise ValueError("Expected chat or responses")
        self._key = os.environ.get(key_name, "")
        if (api == "responses" and not self._key) or not re.fullmatch(
            r"[!-~]*", self._key
        ):
            raise ValueError(f"Missing or invalid {key_name}")
        self.model, self.api, self.timeout = model, api, timeout
        self.metadata = {"provider": api, "model": model}
        self.turn = {}
        self._closed = threading.Event()
        self._busy = threading.Lock()

    def _body(self, prompt, image):
        if not isinstance(prompt, str):
            raise _Failure("Expected a text prompt")
        try:
            data = image.read_bytes()
        except OSError:
            raise _Failure("Could not read PNG observation") from None
        if not data.startswith(b"\x89PNG\r\n\x1a\n"):
            raise _Failure("Expected a PNG observation")
        url = "data:image/png;base64," + base64.b64encode(data).decode("ascii")
        payload = {"model": self.model, "stream": True}
        if self.api == "chat":
            content = [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": url}},
            ]
            payload["messages"] = [{"role": "user", "content": content}]
        else:
            content = [
                {"type": "input_text", "text": prompt},
                {"type": "input_image", "image_url": url},
            ]
            payload["input"] = [{"role": "user", "content": content}]
            payload["store"] = False
        return json.dumps(payload).encode("utf-8")

    @contextmanager
    def _request(self, body, headers, stopped):
        scheme, host, port, path = self._endpoint
        client = (
            http.client.HTTPSConnection
            if scheme == "https"
            else http.client.HTTPConnection
        )
        conn = client(host, port, timeout=self.timeout)
        with _connected(conn, stopped):
            conn.request("POST", path, body, headers)
            with conn.getresponse() as response:
                yield response

    def stream(
        self, prompt: str, image: Path, cancel: threading.Event
    ) -> Iterator[str]:
        if self._closed.is_set():
            raise RuntimeError("SSE provider is closed")
        if not self._busy.acquire(blocking=False):
            raise RuntimeError("SSE provider already streaming")
        start = time.monotonic()
        deadline = start + self.timeout
        self.turn = {
            "status": "running",
            "deltas": 0,
            "chars": 0,
            "first_delta_ms": None,
        }

        def cancelled():
            return cancel.is_set() or self._closed.is_set()

        def stopped():
            return cancelled() or time.monotonic() >= deadline

        def elapsed():
            return round((time.monotonic() - start) * 1000, 3)

        try:
            if cancelled():
                return
            body = self._body(prompt, image)
            headers = {
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
                "Connection": "close",
            }
            if self._key:
                headers["Authorization"] = "Bearer " + self._key
            with self._request(body, headers, stopped) as response:
                self.turn["http_status"] = response.status
                if response.status != 200:
                    raise _Failure(f"SSE request failed (HTTP {response.status})")
                if response.headers.get_content_type() != "text/event-stream":
                    raise _Failure("Expected a text/event-stream response")
                for text in _deltas(response, self.api):
                    if stopped():
                        break
                    if not self.turn["deltas"]:
                        self.turn["first_delta_ms"] = elapsed()
                    self.turn["deltas"] += 1
                    self.turn["chars"] += len(text)
                    yield text
            if stopped():
                raise _Failure("SSE interrupted")
            if not self.turn["deltas"]:
                raise _Failure("SSE generation contained no text")
            self.turn["status"] = "completed"
        except Exception as exc:
            if cancelled():
                return
            if isinstance(exc, TimeoutError) or time.monotonic() >= deadline:
                self.turn["status"] = "timeout"
                raise TimeoutError("SSE request timed out") from None
            self.turn["status"] = "failed"
            if isinstance(exc, _Failure):
                raise
            # HTTP exceptions can embed a status line, malformed bytes or a URL.
            raise RuntimeError("SSE transport or event decoding failed") from None
        finally:
            if self.turn["status"] == "running":
                self.turn["status"] = "interrupted"
            self.turn["elapsed_ms"] = elapsed()
            self._busy.release()

    def close(self):
        self._closed.set()
