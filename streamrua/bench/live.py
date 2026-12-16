"""Loopback-only manual edits. The web handler cannot call the physics engine."""

from __future__ import annotations

import io
import json
import queue
import secrets
import threading
import time
from contextlib import suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit


class Live:
    def __init__(self, port, session):
        self.session = session
        self.prefix = "/" + secrets.token_urlsafe(20) + "/"
        self.finished = False
        self.snapshot = {}
        self.jpeg = None
        self.published = None
        self.lock = threading.Lock()
        self.page = Path(__file__).with_name("live.html").read_bytes()
        fonts = Path(__file__).resolve().parents[2] / "docs/fonts"
        self.fonts = {
            name: (fonts / name).read_bytes()
            for name in ("DM-Sans.ttf", "SkydiveHan.ttf")
            if (fonts / name).is_file()
        }
        live = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def setup(self):
                super().setup()
                self.connection.settimeout(4)

            def reply(self, status, data=b"", mime="text/plain"):
                self.send_response(status)
                self.send_header("Content-Type", mime)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("Referrer-Policy", "same-origin")
                self.send_header("X-Frame-Options", "DENY")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header(
                    "Content-Security-Policy",
                    "default-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'",
                )
                self.end_headers()
                with suppress(BrokenPipeError, ConnectionResetError):
                    self.wfile.write(data)

            def route(self):
                if self.headers.get("Host") not in live.hosts:
                    return None
                path = urlsplit(self.path).path
                return (
                    path[len(live.prefix) :] if path.startswith(live.prefix) else None
                )

            def do_GET(self):
                name = self.route()
                if name == "":
                    return self.reply(200, live.page, "text/html; charset=utf-8")
                if name in live.fonts:
                    return self.reply(200, live.fonts[name], "font/ttf")
                if name == "state":
                    return self.reply(
                        200, json.dumps(live.snapshot).encode(), "application/json"
                    )
                if name == "camera":
                    data = live.frame()
                    return (
                        self.reply(200, data, "image/jpeg") if data else self.reply(204)
                    )
                self.reply(404)

            def do_POST(self):
                if (
                    self.route() != "input"
                    or self.headers.get("Origin")
                    not in (None, "http://" + self.headers.get("Host", ""))
                    or self.headers.get("X-StreamRUA") != live.prefix
                    or self.headers.get_content_type() != "application/json"
                ):
                    return self.reply(403)
                try:
                    length = int(self.headers["Content-Length"])
                    if not 0 < length <= 2048:
                        return self.reply(413)
                    msg = json.loads(self.rfile.read(length))
                    text = msg["text"].strip()
                    if not text or len(text) > 400 or not text.isprintable():
                        return self.reply(400)
                    if live.finished or (
                        text != "/stop"
                        and (
                            live.snapshot.get("locked")
                            or msg.get("version") != live.snapshot.get("version")
                        )
                    ):
                        return self.reply(409)
                    session.incoming.put_nowait(
                        (text, "web", time.monotonic_ns(), msg.get("version"))
                    )
                except (TypeError, AttributeError, ValueError, KeyError):
                    return self.reply(400)
                except queue.Full:
                    return self.reply(429)
                return self.reply(202)

        self.server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self.hosts = {
            f"{h}:{self.server.server_port}" for h in ("127.0.0.1", "localhost")
        }
        self.thread = threading.Thread(
            target=self.server.serve_forever, args=(0.1,), daemon=True
        )
        self.update()
        self.thread.start()
        print(
            f"Live http://127.0.0.1:{self.server.server_port}{self.prefix}", flush=True
        )

    def frame(self):
        current = getattr(self.session.log, "latest", None)
        if current is None:
            return None
        with self.lock:
            if self.published != current[0]:
                data = io.BytesIO()
                current[1].save(data, format="JPEG", quality=90)
                self.jpeg = data.getvalue()
                self.published = current[0]
            return self.jpeg

    def update(self, status=None):
        s = self.session
        if hasattr(s, "live_state"):
            self.snapshot = s.live_state(status)
            return
        self.snapshot = {
            "scene": s.opts.scene,
            "model": Path(s.opts.model).name,
            "native": s.env.info["native"],
            "task": s.env.info["task"],
            "choices": list(s.env.instructions.values()),
            "step": s.state["step"],
            "version": s.version,
            "owner": s.owner,
            "locked": s.index > 0,
            "message": s.history[-1]["text"] if s.history else "",
            "action": s.active,
            "lines": s.plan.program.lines.copy() if s.plan else [],
            "output": (
                s.plan.program.text
                + ("\n\n" + s.review.program.text if s.staged and s.review else "")
                if s.plan
                else ""
            ),
            "staged": s.staged,
            "timing": {
                k: round((v - s.timing["received"]) / 1e6)
                for k, v in s.timing.items()
                if k != "received"
            },
            "backend": s.env.info["backend"],
            "paused": s.paused,
            "frame": getattr(s.log, "latest", [-1])[0],
            "status": status
            or (
                "locked"
                if s.index > 0
                else "ready"
                if not s.version
                else "thinking"
                if s.owner != s.version
                else "holding"
                if s.done
                else "moving"
            ),
        }

    def finish(self):
        self.finished = True
        self.update("finished")
        time.sleep(0.3)

    def close(self):
        self.finished = True
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(1)
