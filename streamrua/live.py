"""Local-only commands and a frame-numbered stream. No upload or network services."""

from __future__ import annotations

import ipaddress
import json
import secrets
import struct
import sys
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from .evidence import encode, now
from .input_viewer import Recent, html


def terminal(gate):
    for line in sys.stdin:
        text = line.strip()
        if not text:
            state = gate.public()
            if not state["requested"]:
                text = "把橙汁放进篮子里。"
            elif state["phase"] == "paused":
                text = "请解除暂停，恢复之前的任务。"
            else:
                text = "继续刚才的任务。"
        try:
            v = gate.submit(text, "terminal", pause=text == "/pause")
            print("Submitted", v, text, flush=True)
        except ValueError as e:
            print(e, flush=True)


class Server:
    def __init__(self, gate, port, voice, *, camera=False):
        self.g = gate
        self.voice = voice
        self.cv = threading.Condition()
        self.frames = deque(maxlen=8)
        self.closed = False
        self.key = secrets.token_urlsafe(24)
        self.recent = Recent()
        app = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def handle_one_request(self):
                # A tab can discard an idle keep-alive connection with a TCP
                # reset while the server is waiting for its next request line.
                self.raw_requestline = None
                try:
                    super().handle_one_request()
                except ConnectionResetError:
                    if self.raw_requestline is not None:
                        raise
                    self.close_connection = True

            def log_message(self, *args):
                pass

            def trusted(self):
                # Only loopback Host and same-origin writes, including SSH forwards.
                host = self.headers.get("Host", "")
                if (
                    len(self.headers.get_all("Host", [])) != 1
                    or len(self.headers.get_all("Origin", [])) > 1
                    or any(c in host for c in "@/?#")
                    or host.endswith(":")
                ):
                    return False
                try:
                    parsed = urlparse("http://" + host)
                    if parsed.port == 0:
                        return False
                    if (
                        parsed.hostname != "localhost"
                        and not ipaddress.ip_address(parsed.hostname).is_loopback
                    ):
                        return False
                except (TypeError, ValueError):
                    return False
                origin = self.headers.get("Origin")
                return origin is None or origin in {"http://" + host, "https://" + host}

            def reply(self, payload, status=200, mime="application/json"):
                data = (
                    payload if isinstance(payload, bytes) else encode(payload).encode()
                )
                self.send_response(status)
                self.send_header("Content-Type", mime)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("X-Frame-Options", "DENY")
                self.send_header("Cache-Control", "no-store")
                try:
                    self.end_headers()
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError):
                    self.close_connection = True

            def do_GET(self):
                if not self.trusted():
                    return self.reply({}, 403)
                if camera and self.path.startswith("/inputs"):
                    if self.headers.get_all("X-StreamRUA") != [app.key]:
                        return self.reply({}, 403)
                    suffix = self.path.removeprefix("/inputs/")
                    if suffix == "list":
                        return self.reply(gate.recent())
                    seq, _, ext = suffix.partition(".")
                    if seq.isascii() and seq.isdecimal() and len(seq) <= 10:
                        item = gate.lookup(int(seq))
                        if item and ext == "png":
                            return self.reply(item[0], mime="image/png")
                        if item and not ext:
                            return self.reply(item[1])
                    return self.reply({}, 404)
                if self.path == "/inputs":
                    return self.reply(html(key=app.key), mime="text/html; charset=utf-8")
                if self.path.startswith("/inputs/"):
                    if self.headers.get_all("X-StreamRUA") != [app.key]:
                        return self.reply({}, 403)
                    suffix = self.path[8:]
                    if suffix == "list":
                        return self.reply(
                            dict(
                                model=gate.checkpoint,
                                requests=app.recent.index(
                                    tuple(getattr(gate.log, "events", ()))
                                ),
                            )
                        )
                    if suffix.isascii() and suffix.isdecimal() and len(suffix) <= 10:
                        entry = app.recent.get(int(suffix))
                        if entry is not None:
                            return self.reply(entry)
                    return self.reply({}, 404)
                if self.path == "/":
                    page = "camera/console.html" if camera else "live.html"
                    content = (Path(__file__).parent / page).read_text().replace("SESSION_TOKEN", app.key)
                    return self.reply(content.encode(), mime="text/html; charset=utf-8")
                if self.path == "/fonts/SkydiveHan.ttf":
                    font = (
                        Path(__file__).resolve().parents[1]
                        / "docs/fonts/SkydiveHan.ttf"
                    )
                    return self.reply(font.read_bytes(), mime="font/ttf")
                if self.path == "/state":
                    return self.reply(
                        dict(**gate.public(), voice=bool(voice), clock_ns=now())
                    )
                if self.path == "/frames":
                    # A new viewer starts at the current image. Give each
                    # connected viewer its own cursor so a short scheduling
                    # delay cannot silently overwrite a published step.
                    with app.cv:
                        last = app.frames[-1][0] - 1 if app.frames else -1
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.close_connection = True
                    try:
                        while True:
                            with app.cv:
                                app.cv.wait_for(
                                    lambda last=last: (
                                        app.closed
                                        or (app.frames and app.frames[-1][0] > last)
                                    )
                                )
                                if app.closed:
                                    return
                                last, packet = next(
                                    pair for pair in app.frames if pair[0] > last
                                )
                            self.wfile.write(packet)
                    except (BrokenPipeError, ConnectionResetError):
                        return
                return self.reply({}, 404)

            def do_POST(self):
                self.close_connection = True
                if not self.trusted() or self.headers.get("X-StreamRUA") != app.key:
                    return self.reply({}, 403)
                try:
                    if (
                        self.headers.get("Transfer-Encoding")
                        or len(self.headers.get_all("Content-Length", [])) != 1
                    ):
                        raise ValueError("Expected one Content-Length")
                    size = int(self.headers["Content-Length"])
                    if not 0 <= size <= 36000:
                        raise ValueError("Invalid length")
                    data = self.rfile.read(size)
                    if len(data) != size:
                        raise ValueError("Incomplete request")
                    if self.path == "/command":
                        j = json.loads(data)
                        text = j.get("text")
                        if not isinstance(text, str):
                            raise ValueError("Text required")
                        text.encode(
                            "utf-8"
                        )  # Reject unpaired surrogates before dispatch.
                        if type(j.get("version")) is not int or j["version"] < 0:
                            raise ValueError("Invalid version")
                        if j.get("control") not in (None, "text", "pause"):
                            raise ValueError("Unknown control")
                        v = gate.submit(
                            text,
                            "web",
                            expected=j["version"],
                            pause=j.get("control") == "pause",
                        )
                        return self.reply({"version": v})
                    if voice and self.path in (
                        "/voice/start",
                        "/voice/pcm",
                        "/voice/cancel",
                    ):
                        uid = self.headers["X-Utterance"]
                        if len(self.headers.get_all("X-Utterance", [])) != 1 or not uid:
                            raise ValueError("Missing or duplicate utterance ID")
                        if self.path == "/voice/start":
                            versions = self.headers.get_all("X-Request-Version", [])
                            if len(versions) != 1 or not versions[0].isdecimal():
                                raise ValueError("Expected one request version")
                            voice.start(uid, expected=int(versions[0]))
                        elif self.path == "/voice/cancel":
                            voice.cancel(uid)
                        else:
                            voice.feed(uid, int(self.headers["X-Chunk"]), data)
                        return self.reply({})
                    return self.reply({}, 404)
                except (TypeError, ValueError, KeyError, AttributeError) as e:
                    return self.reply({"error": str(e)}, 409)

        self.http = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self.thread = threading.Thread(target=self.http.serve_forever, daemon=True)
        self.thread.start()
        print(f"Local console   http://127.0.0.1:{self.http.server_port}/", flush=True)

    def publish(self, row, jpeg):
        header = encode(
            dict(
                step=row["step"],
                begin_ns=row["begin_ns"],
                active=row["version"],
                phase=row["phase"],
                target=row["target"],
                requested=row["requested"],
                arm=row.get("arm"),
                held=next((o for o, c in row["contacts"].items() if c["grasp"]), None),
                native=row["libero_success"],
                length=len(jpeg),
            )
        ).encode()
        return self._packet(row["step"], header, jpeg)

    def publish_camera(self, state, jpeg):
        fields = ("step", "active", "requested", "phase", "current", "hand")
        header = encode({k: state[k] for k in fields} | {"length": len(jpeg)}).encode()
        return self._packet(state["step"], header, jpeg)

    def _packet(self, step, header, jpeg):
        with self.cv:
            self.frames.append((step, struct.pack("!I", len(header)) + header + jpeg))
            self.cv.notify_all()
            return now()

    def close(self):
        if self.frames:
            time.sleep(1.5)
        with self.cv:
            self.closed = True
            self.cv.notify_all()
        self.http.shutdown()
        self.http.server_close()
        self.thread.join()
