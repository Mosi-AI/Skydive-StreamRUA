"""Bounded, local HF Chat Completions server for a single image per request."""

from __future__ import annotations

import hmac
import ipaddress
import json
import os
import queue
import re
import select
import signal
import socket
import sys
import tempfile
import threading
import time
import uuid
from contextlib import ExitStack, closing, redirect_stdout, suppress
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from socketserver import TCPServer

from .api_payload import MAX_BODY, InvalidRequest, parse_chat

_POLL = 0.025


def _validate(host, model, key, timeout):
    try:
        address = ipaddress.IPv4Address(host)
    except ipaddress.AddressValueError:
        raise ValueError("Use a numeric IPv4 bind address") from None
    if not re.fullmatch(r"[!-~]*", key) or (not address.is_loopback and len(key) < 16):
        raise ValueError(
            "Set a valid STREAMRUA_SERVE_KEY (16+ characters off loopback)"
        )
    if len(model) > 256 or not re.fullmatch(
        r"[a-zA-Z0-9][a-zA-Z0-9._:-]*(?:/[a-zA-Z0-9][a-zA-Z0-9._:-]*)?", model
    ):
        raise ValueError("Invalid public model name")
    if not 0 < timeout <= threading.TIMEOUT_MAX:
        raise ValueError("Invalid request timeout")


class ModelServer(ThreadingHTTPServer):
    """The caller owns engine. Join all request threads before returning it."""

    daemon_threads = False
    request_queue_size = 8

    def __init__(self, address, engine, model, *, key="", timeout=120.0):
        _validate(address[0], model, key or "", timeout)
        self.engine = engine
        self.model = model
        self.key = key or ""
        self.request_timeout = timeout
        self.created = int(time.time())
        self.stopping = threading.Event()
        self._clients = {}
        self._guard = threading.Lock()
        self.admission = threading.BoundedSemaphore(3)
        self.model_lock = threading.Lock()
        super().__init__(address, _Handler)

    def server_bind(self):
        # HTTPServer normally performs a reverse DNS lookup.
        TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address

    def verify_request(self, request, client_address):
        # Reserve a slot before ThreadingMixIn creates a handler. Track absolute
        # upload deadlines so trickling bytes cannot indefinitely refresh a slot.
        with self._guard:
            if len(self._clients) < 8 and not self.stopping.is_set():
                self._clients[request] = time.monotonic() + min(
                    10, self.request_timeout
                )
                return True
        with suppress(OSError):
            request.settimeout(0.1)
            request.sendall(
                b"HTTP/1.1 503 Service Unavailable\r\nConnection: close\r\nContent-Length: 0\r\n\r\n"
            )
        return False

    def shutdown_request(self, request):
        with self._guard:
            self._clients.pop(request, None)
        super().shutdown_request(request)

    def service_actions(self):
        now = time.monotonic()
        with self._guard:
            for client, deadline in self._clients.items():
                if self.stopping.is_set() or now >= deadline:
                    with suppress(OSError):
                        client.shutdown(socket.SHUT_RDWR)

    def received(self, client):
        with self._guard:
            self._clients[client] = float("inf")

    def handle_error(self, request, client_address):
        # Never log request data or exception details.
        pass

    def server_close(self):
        self.stopping.set()
        self.service_actions()
        super().server_close()


def _generate(engine, chat, cancel, events):
    """The request handler holds model_lock until this thread has exited."""

    def publish(item):
        while not cancel.is_set():
            try:
                events.put(item, timeout=_POLL)
                return
            except queue.Full:
                continue

    try:
        suffix = ".png" if chat.image.startswith(b"\x89PNG") else ".jpg"
        with tempfile.NamedTemporaryFile(suffix=suffix) as image:
            image.write(chat.image)
            image.flush()
            old_limit = engine.limit
            try:
                if chat.max_tokens is not None:
                    engine.limit = chat.max_tokens
                with closing(
                    engine.stream(chat.prompt, Path(image.name), cancel)
                ) as stream:
                    for delta in stream:
                        if cancel.is_set():
                            return
                        if not isinstance(delta, str):
                            raise TypeError
                        if delta:
                            publish(delta)
                turn = engine.turn
                if turn.get("status", "completed") != "completed":
                    raise RuntimeError
                reason = "length" if turn.get("finish_reason") == "length" else "stop"
                prompt = turn.get("tokens_in", 0)
                generated = len(turn.get("ids", []))
            finally:
                engine.limit = old_limit
        publish(
            (
                reason,
                {
                    "prompt_tokens": prompt,
                    "completion_tokens": generated,
                    "total_tokens": prompt + generated,
                },
            )
        )
    except Exception:  # noqa: BLE001 - never expose engine errors or local paths
        publish(None)


def _encode(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: ModelServer
    streaming = False

    def log_message(self, *args):
        pass

    def _headers(self, status, mime, size=None):
        self.send_response_only(status)
        self.send_header("Content-Type", mime)
        self.send_header("Connection", "close")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if size is not None:
            self.send_header("Content-Length", str(size))
        if status == 401:
            self.send_header("WWW-Authenticate", "Bearer")
        self.end_headers()

    def _json(self, status, obj):
        body = _encode(obj)
        self._headers(status, "application/json", len(body))
        if self.command != "HEAD":
            self.wfile.write(body)

    def _event(self, obj):
        self.wfile.write(b"data: " + _encode(obj) + b"\n\n")

    def _error(self, status, message=None):
        kind = "server_error" if status >= 500 else "invalid_request_error"
        obj = {"error": {"message": message or HTTPStatus(status).phrase, "type": kind}}
        if self.streaming:
            self._event(obj)
        else:
            self._json(status, obj)

    def send_error(self, code, message=None, explain=None):
        # BaseHTTPRequestHandler's diagnostics can include the raw request.
        self._error(405 if code == 501 else code)

    def handle_expect_100(self):
        self._error(417)
        return False

    def handle(self):
        self.deadline = time.monotonic() + self.server.request_timeout
        self.connection.settimeout(min(5.0, self.server.request_timeout))
        self.close_connection = True
        try:
            self.handle_one_request()
        except (ConnectionError, TimeoutError):
            pass
        except Exception:  # noqa: BLE001 - fixed public error
            with suppress(OSError):
                self._error(500)

    def parse_request(self):
        if not super().parse_request():
            return False
        headers = self.headers
        if (
            len(headers) > 64
            or sum(len(k) + len(v) for k, v in headers.items()) > 32768
        ):
            self._error(431)
            return False
        if (
            headers.defects
            or self.request_version not in ("HTTP/1.0", "HTTP/1.1")
            or any(not re.fullmatch(r"[\t -~]*", value) for value in headers.values())
            or self.requestline.split()[1] != self.path
            or "Transfer-Encoding" in headers
            or "Expect" in headers
        ):
            self._error(400)
            return False
        if "Origin" in headers:
            self._error(403)
            return False
        local, port = self.connection.getsockname()
        hosts = {local}
        if ipaddress.IPv4Address(local).is_loopback:
            hosts.add("localhost")
        hosts |= {f"{name}:{port}" for name in hosts}
        if (
            len(headers.get_all("Host", [])) != 1
            or headers["Host"].lower() not in hosts
        ):
            self._error(400)
            return False
        if self.server.key and not (self.command == "GET" and self.path == "/health"):
            auth = headers.get_all("Authorization", [])
            if len(auth) != 1 or not hmac.compare_digest(
                auth[0].encode("latin-1"), b"Bearer " + self.server.key.encode("ascii")
            ):
                self._error(401)
                return False
        return True

    def do_GET(self):
        if self.headers.get_all("Content-Length", ["0"]) != ["0"]:
            self._error(400)
        elif self.path == "/health":
            self._json(200, {"status": "ok"})
        elif self.path == "/v1/models":
            model = {
                "id": self.server.model,
                "object": "model",
                "created": self.server.created,
                "owned_by": "streamrua",
            }
            self._json(200, {"object": "list", "data": [model]})
        else:
            self._error(404)

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            return self._error(404)
        lengths = self.headers.get_all("Content-Length", [])
        if not lengths:
            return self._error(411)
        if len(lengths) != 1 or not re.fullmatch(r"[0-9]{1,12}", lengths[0]):
            return self._error(400)
        size = int(lengths[0])
        if size > MAX_BODY:
            return self._error(413)
        types = self.headers.get_all("Content-Type", [])
        if (
            "Content-Encoding" in self.headers
            or len(types) != 1
            or not re.fullmatch(
                r'application/json(?:\s*;\s*charset\s*=\s*(?:utf-8|"utf-8"))?',
                types[0],
                re.IGNORECASE,
            )
        ):
            return self._error(415)
        if not self.server.admission.acquire(False):
            return self._error(429)
        try:
            body = self.rfile.read(size)
            self.server.received(self.connection)
            if len(body) != size:
                return self._error(400)
            try:
                chat = parse_chat(body, self.server.model)
            except InvalidRequest as exc:
                return self._error(exc.status, str(exc))
            del body
            self._complete(chat)
        finally:
            self.server.admission.release()

    def _check(self):
        if self.server.stopping.is_set():
            raise ConnectionAbortedError
        if time.monotonic() >= self.deadline:
            raise TimeoutError
        if select.select([self.connection], [], [], 0)[0] and not self.connection.recv(
            1, socket.MSG_PEEK
        ):
            raise ConnectionAbortedError

    def _complete(self, chat):
        lock = self.server.model_lock
        end = time.monotonic() + 2.0
        try:
            while not lock.acquire(timeout=_POLL):
                self._check()
                if time.monotonic() >= end:
                    return self._error(429)
            try:
                self._check()
                self._reply(chat)
            finally:
                lock.release()
        except TimeoutError:
            self._error(504)

    def _reply(self, chat):
        meta = {
            "id": "chatcmpl-" + uuid.uuid4().hex,
            "created": int(time.time()),
            "model": self.server.model,
        }

        def chunk(delta, reason=None):
            choice = {"index": 0, "delta": delta, "finish_reason": reason}
            self._event(
                {**meta, "object": "chat.completion.chunk", "choices": [choice]}
            )

        cancel = threading.Event()
        events = queue.Queue(maxsize=4)
        worker = threading.Thread(
            target=_generate, args=(self.server.engine, chat, cancel, events)
        )
        if chat.stream:
            self._headers(200, "text/event-stream")
            self.streaming = True
            chunk({"role": "assistant"})
        worker.start()
        try:
            parts = []
            while True:
                try:
                    item = events.get(timeout=_POLL)
                except queue.Empty:
                    self._check()
                    continue
                self._check()
                if item is None:
                    return self._error(500)
                if not isinstance(item, str):
                    reason, usage = item
                    break
                if chat.stream:
                    chunk({"content": item})
                else:
                    parts.append(item)
            if chat.stream:
                chunk({}, reason)
                self.wfile.write(b"data: [DONE]\n\n")
            else:
                choice = {
                    "index": 0,
                    "message": {"role": "assistant", "content": "".join(parts)},
                    "finish_reason": reason,
                }
                self._json(
                    200,
                    {
                        **meta,
                        "object": "chat.completion",
                        "choices": [choice],
                        "usage": usage,
                    },
                )
        except TimeoutError:
            cancel.set()
            self._error(504)
        except BaseException:
            cancel.set()
            raise
        finally:
            worker.join()


def run(args) -> int:
    """CLI entry point. Load only a local HF model, and own it for this run."""
    from . import provider, weights

    key = os.environ.get("STREAMRUA_SERVE_KEY", "")
    name = args.served_model_name
    if name is None:
        if args.model.lower() not in weights.ALIASES:
            print("A local directory requires --served-model-name", file=sys.stderr)
            return 2
        name = args.model
    try:
        _validate(args.host, name, key, args.timeout)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2
    try:
        with ExitStack() as stack:
            if threading.current_thread() is threading.main_thread():
                for sig in (signal.SIGINT, signal.SIGTERM):
                    old = signal.signal(sig, signal.default_int_handler)
                    stack.callback(signal.signal, sig, old)
            with redirect_stdout(sys.stderr):
                engine = provider.provider(
                    "hf", args.model, args.device, None, args.timeout
                )
            stack.callback(engine.close)
            address = (args.host, args.port)
            server = stack.enter_context(
                ModelServer(address, engine, name, key=key, timeout=args.timeout)
            )
            url = f"http://{args.host}:{server.server_port}/v1"
            print(json.dumps({"base_url": url, "model": name}), flush=True)
            server.serve_forever(poll_interval=0.1)
    except KeyboardInterrupt:
        pass
    except Exception:  # noqa: BLE001 - loader exceptions may contain local paths
        print("Unable to load or serve the local HF model", file=sys.stderr)
        return 1
    return 0
