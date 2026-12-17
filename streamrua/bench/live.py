"""Loopback-only manual edits. The web handler cannot call the physics engine."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import queue
import secrets
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

# Served from this page's private prefix. The context performs the resampling.
# The worklet leaves its output silent so connecting it cannot echo the mic.
PCM_WORKLET = b"""
class PCM extends AudioWorkletProcessor {
  process(inputs) {
    const channel = inputs[0][0];
    if (channel) {
      const pcm = new DataView(new ArrayBuffer(channel.length * 2));
      for (let i = 0; i < channel.length; i++) {
        const sample = Math.max(-32768, Math.min(32767, Math.round(channel[i] * 32768)));
        pcm.setInt16(i * 2, sample, true);
      }
      this.port.postMessage(pcm.buffer, [pcm.buffer]);
    }
    return true;
  }
}
registerProcessor("streamrua-pcm", PCM);
"""


@dataclass
class _Capture:
    uid: str
    version: int
    speech: object
    last: float
    index: int = 0
    size: int = 0


class _Microphone:
    """One ordered upload per session. Never call simulation methods from HTTP."""

    IDLE_SECONDS = 3.0
    BYTES_PER_SECOND = 16000 * 2
    MAX_BYTES = 30 * BYTES_PER_SECOND

    def __init__(self, live):
        self.live = live
        self.lock = threading.Lock()
        self.active = None

    def current(self, version):
        s = self.live.snapshot
        return (
            not self.live.finished
            and not self.live.stopping
            and s.get("voice") is True
            and not s.get("locked", True)
            and s.get("status") not in ("locked", "finished")
            and type(version) is int
            and version >= 0
            and version == s.get("version")
        )

    def _drop(self):
        held, self.active = self.active, None
        if not held:
            return False
        try:
            held.speech.cancel(held.uid)
        except (ValueError, RuntimeError):
            return False
        return True

    def _expired(self, held):
        return (
            not self.current(held.version)
            or held.speech is not getattr(self.live.session, "speech", None)
            or time.monotonic() - held.last >= self.IDLE_SECONDS
        )

    def expire(self):
        # Called on the HTTP loop, even if the browser disappears between packets.
        if self.active and self.lock.acquire(blocking=False):
            try:
                if self.active and self._expired(self.active):
                    self._drop()
            finally:
                self.lock.release()

    def start(self, version, lead_samples=None, trim_samples=0):
        with self.lock:
            if self.active and self._expired(self.active):
                self._drop()
            speech = getattr(self.live.session, "speech", None)
            if (
                not speech
                or self.active
                or not self.current(version)
                or self.live.snapshot.get("listening")
            ):
                raise ValueError
            uid = secrets.token_hex(16)
            if lead_samples is None:
                speech.start(uid, expected=version)
            elif hasattr(speech, "start_detected"):
                speech.start_detected(
                    uid,
                    expected=version,
                    lead_samples=lead_samples,
                    trim_samples=trim_samples,
                )
            else:
                raise ValueError("No hands-free support in this session")
            self.active = _Capture(uid, version, speech, time.monotonic())
            if self._expired(self.active):
                self._drop()
                raise ValueError
            return uid

    def feed(self, uid, index, data):
        with self.lock:
            held = self.active
            if not held or held.uid != uid:
                raise ValueError
            if (
                held.index != index
                or self._expired(held)
                or len(data) % 2
                or held.size + len(data) > self.MAX_BYTES
                or (not data and not held.size)
            ):
                self._drop()
                raise ValueError
            try:
                held.speech.feed(uid, index, data)
            except (ValueError, RuntimeError):
                self._drop()
                raise
            if not data:
                self.active = None
            else:
                held.last = time.monotonic()
                held.index += 1
                held.size += len(data)

    def cancel(self, uid):
        with self.lock:
            return bool(self.active and self.active.uid == uid and self._drop())

    def close(self):
        with self.lock:
            self._drop()


class Live:
    def __init__(self, port, session):
        self.session = session
        self.prefix = "/" + secrets.token_urlsafe(20) + "/"
        self.finished = False
        self.stopping = False
        self.snapshot = {}
        self.mic = _Microphone(self)
        self.jpeg = None
        self.published = None
        self.lock = threading.Lock()
        self.page = Path(__file__).with_name("live.html").read_bytes()
        script = self.page.split(b"<script>", 1)[1].split(b"</script>", 1)[0]
        digest = base64.b64encode(hashlib.sha256(script).digest()).decode()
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
                voice = live.voice_enabled()
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", mime)
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Referrer-Policy", "same-origin")
                    self.send_header("X-Frame-Options", "DENY")
                    self.send_header("X-Content-Type-Options", "nosniff")
                    self.send_header(
                        "Permissions-Policy",
                        "camera=(), microphone=" + ("(self)" if voice else "()"),
                    )
                    self.send_header(
                        "Content-Security-Policy",
                        "default-src 'self'; img-src 'self' data:; style-src 'unsafe-inline'; "
                        f"script-src 'self' 'sha256-{digest}'; worker-src 'self'; "
                        "object-src 'none'; frame-ancestors 'none'; base-uri 'none'; "
                        "form-action 'none'",
                    )
                    self.end_headers()
                    self.wfile.write(data)
                    return True
                except OSError:
                    self.close_connection = True
                    return False

            def single(self, key):
                values = self.headers.get_all(key, [])
                return values[0] if len(values) == 1 else None

            def route(self):
                host = self.single("Host")
                if host not in live.hosts or self.headers.get_all("Origin", []) not in (
                    [],
                    ["http://" + host],
                ):
                    return None
                path = self.path.partition("?")[0]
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
                    state = live.snapshot
                    if state.get("voice") and not live.voice_enabled():
                        state = {
                            **state,
                            "voice": False,
                            "listening": False,
                            "subtitle": "",
                        }
                    return self.reply(
                        200, json.dumps(state).encode(), "application/json"
                    )
                if name == "voice/pcm.js" and live.voice_enabled():
                    return self.reply(200, PCM_WORKLET, "text/javascript")
                if name == "camera":
                    data = live.frame()
                    return (
                        self.reply(200, data, "image/jpeg") if data else self.reply(204)
                    )
                self.reply(404)

            def do_POST(self):
                self.close_connection = True
                name = self.route()
                if not name or self.single("X-StreamRUA") != live.prefix:
                    return self.reply(403)
                if name != "input" and not (
                    name in {"voice/start", "voice/pcm", "voice/cancel"}
                    and live.voice_enabled()
                ):
                    return self.reply(404)
                binary = name in ("voice/pcm", "voice/cancel")
                uid = self.single("X-Utterance") if binary else None
                if binary and not uid:
                    return self.reply(400)
                if not binary and "X-Utterance" in self.headers:
                    return self.reply(400)
                mime = "application/octet-stream" if binary else "application/json"
                if (
                    not self.single("Content-Type")
                    or self.headers.get_content_type() != mime
                ):
                    return self.reply(403)
                length = self.single("Content-Length") or ""
                if (
                    "Transfer-Encoding" in self.headers
                    or "Content-Encoding" in self.headers
                    or not length.isascii()
                    or not length.isdecimal()
                ):
                    return self.reply(400)
                limit = live.mic.BYTES_PER_SECOND if name == "voice/pcm" else 2048
                if len(length) > 6 or int(length) > limit:
                    if uid:
                        live.mic.cancel(uid)
                    return self.reply(413)
                try:
                    data = self.rfile.read(int(length))
                    if len(data) != int(length):
                        raise ValueError
                    if binary:
                        return self.audio(name, uid, data)
                    msg = json.loads(data)
                    if not isinstance(msg, dict):
                        raise TypeError
                    if name == "voice/start":
                        if (
                            set(msg)
                            not in (
                                {"version"},
                                {"version", "lead_samples", "trim_samples"},
                            )
                            or type(msg["version"]) is not int
                        ):
                            raise ValueError
                        if "lead_samples" in msg and (
                            type(msg["lead_samples"]) is not int
                            or msg["lead_samples"] not in range(960, 3201, 320)
                            or type(msg["trim_samples"]) is not int
                            or not 0 <= msg["trim_samples"] <= msg["lead_samples"] - 320
                        ):
                            raise ValueError
                        try:
                            uid = live.mic.start(
                                msg["version"],
                                msg.get("lead_samples"),
                                msg.get("trim_samples", 0),
                            )
                        except (ValueError, RuntimeError):
                            return self.reply(409)
                        if not self.reply(
                            201, json.dumps({"uid": uid}).encode(), "application/json"
                        ):
                            live.mic.cancel(uid)
                        return
                    text = msg["text"].strip()
                    if not text or len(text) > 400 or not text.isprintable():
                        return self.reply(400)
                    if (
                        live.finished
                        or live.stopping
                        or (
                            text != "/stop"
                            and (
                                live.snapshot.get("locked")
                                or msg.get("version") != live.snapshot.get("version")
                            )
                        )
                    ):
                        return self.reply(409)
                    session.incoming.put_nowait(
                        (text, "web", time.monotonic_ns(), msg.get("version"))
                    )
                    if text == "/stop":
                        live.stopping = True
                    live.mic.close()
                except (
                    TypeError,
                    AttributeError,
                    ValueError,
                    KeyError,
                    OSError,
                    RecursionError,
                ):
                    if uid:
                        live.mic.cancel(uid)
                    return self.reply(400)
                except queue.Full:
                    return self.reply(429)
                return self.reply(202)

            def audio(self, name, uid, data):
                if name == "voice/cancel":
                    if data:
                        return self.reply(400)
                    return self.reply(204 if live.mic.cancel(uid) else 409)
                chunk = self.single("X-Chunk") or ""
                if not chunk.isascii() or not chunk.isdecimal() or len(chunk) > 6:
                    raise ValueError
                try:
                    live.mic.feed(uid, int(chunk), data)
                except (ValueError, RuntimeError):
                    return self.reply(409)
                if not self.reply(204):
                    live.mic.cancel(uid)

        class LocalServer(ThreadingHTTPServer):
            def service_actions(self):
                live.mic.expire()

        self.server = LocalServer(("127.0.0.1", port), Handler)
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

    def voice_enabled(self):
        return self.snapshot.get("voice") is True and bool(
            getattr(self.session, "speech", None)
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
        state = (
            s.live_state(status) if hasattr(s, "live_state") else self._legacy(status)
        )
        voice = bool(getattr(s, "speech", None)) and state.get("voice", True) is True
        self.snapshot = {
            **state,
            "voice": voice,
            "listening": voice and state.get("listening") is True,
            "subtitle": state.get("subtitle", "") if voice else "",
        }

    def _legacy(self, status):
        s = self.session
        return {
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
        self.mic.close()
        self.update("finished")
        time.sleep(0.3)

    def close(self):
        self.finished = True
        self.mic.close()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(1)
