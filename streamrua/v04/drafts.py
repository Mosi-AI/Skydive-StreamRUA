"""Optional independent recognizer for revocable, non-actuating previews.

The normal recognizer consumes *all* packets. The peer gets a duplicate of
the prefix up to a pause, including silence, and flushes just once. It never
sees a filename, a prompt, the endpoint or any subsequent samples.
"""

from __future__ import annotations

import os
import queue
import threading
import time
from array import array
from dataclasses import asdict, dataclass
from pathlib import Path

from ..actions.speech import BASE, RATE, Recognizer
from ..bench.recorder import save
from .voice import Voice

now = time.monotonic_ns
RMS = 310
QUIET = RATE // 5
MINIMUM = RATE * 3 // 10


@dataclass(frozen=True)
class Draft:
    capture: int
    version: int
    packets: int
    text: str
    emitted_ns: int


@dataclass
class Pause:
    samples: int = 0
    quiet: int = 0
    heard: bool = False
    finished: bool = False

    def observe(self, packet):
        """Decide using only packet energy and samples already received."""
        pcm = array("h", packet)
        loud = bool(pcm) and sum(x * x for x in pcm) >= len(pcm) * RMS * RMS
        if self.finished:
            return "withdraw" if loud else "hold"
        self.heard |= loud
        self.samples += len(pcm)
        self.quiet = 0 if loud else self.quiet + len(pcm)
        if self.heard and self.samples >= MINIMUM and self.quiet >= QUIET:
            self.finished = True
            return "flush"
        return "feed"


class DraftVoice(Voice):
    """Preview only. poll() retains the same endpoint and transcript as Voice.

    Read .draft while listening. Invalidate any speculative generation when
    that object disappears or changes. A consumer must not release it unless
    poll() returns a final and .matched equals the specific draft it used.
    The capture number also changes on retries of the same session version.
    """

    def __init__(self, root, lang="zh", *, session=None, recognizer_factory=None):
        super().__init__(
            root, lang, session=session, recognizer_factory=recognizer_factory
        )
        try:
            home = Path(os.getenv("STREAMRUA_HOME", BASE / ".local"))
            folder = (
                os.getenv("STREAMRUA_ASR_EN_DIR", home / "asr/en")
                if lang == "en"
                else None
            )
            self.peer = (
                recognizer_factory()
                if recognizer_factory
                else Recognizer(
                    model_dir=folder, tuning=self.recognizer.meta.get("tuning")
                )
            )
        except BaseException:
            super().close()
            raise
        self._inbox = queue.Queue(512)
        self._draft = None
        self.matched = None
        self._capture = 0
        self._revoked = True
        self._failed = False
        self._events = []
        self._peer_thread = threading.Thread(target=self._decode, daemon=True)
        self._peer_thread.start()

    def _log(self, kind, **values):
        self._events.append(dict(event=kind, ns=now(), capture=self._capture, **values))

    def _withdraw(self, reason):
        if not self._revoked:
            self._revoked = True
            self._log("withdraw", reason=reason)
            self._draft = None

    @property
    def draft(self):
        with self.lock:
            return self._draft

    def start(self, uid, expected=None, *, clip=None):
        with self.lock:
            super().start(uid, expected, clip=clip)
            self._capture += 1
            self._pause = Pause()
            self._revoked = self._failed
            self.matched = self._draft = None
            self._log("start", version=self.active["version"])

    def _cancel(self, rec):
        self._withdraw("cancelled")
        super()._cancel(rec)

    def feed(self, uid, index, data):
        with self.lock:
            super().feed(uid, index, data)
            if self._revoked or not data:
                return
            op = self._pause.observe(data)
            if op == "withdraw":
                self._withdraw("continued_speech")
            elif op != "hold":
                try:
                    self._inbox.put_nowait((self._capture, index + 1, data, op))
                except queue.Full:
                    self._withdraw("peer_backlog")
                    return
                if op == "flush":
                    self._log("flush", packets=index + 1)

    def _decode(self):
        previous = None
        try:
            while not self.stopped.is_set():
                try:
                    n, count, pcm, op = self._inbox.get(timeout=0.05)
                except queue.Empty:
                    continue
                with self.lock:
                    if self._revoked or n != self._capture:
                        continue
                if previous is not None and previous != n:
                    self.peer.accept(b"")
                previous = n
                self.peer.accept(pcm)
                if op != "flush":
                    continue
                text = self.peer.accept(b"")
                previous = None
                with self.lock:
                    if (
                        self._revoked
                        or n != self._capture
                        or not self.active
                        or "final" in self.active
                        or self.active.get("end") is not None
                    ):
                        continue
                    if (
                        not isinstance(text, str)
                        or not text.strip()
                        or not text.isprintable()
                        or len(text) > 400
                    ):
                        self._withdraw("no_preview")
                        continue
                    self._draft = Draft(n, self.active["version"], count, text, now())
                    self._log("preview", draft=asdict(self._draft))
        except Exception as error:  # noqa: BLE001 - the peer cannot disable the primary recognizer
            with self.lock:
                self._failed = True
                self._log("unavailable", reason=type(error).__name__)
                self._withdraw("unavailable")

    def poll(self):
        with self.lock:
            current = self.active
            result = super().poll()
            if current and not self.active:
                self.matched = None
                d = self._draft
                if (
                    result
                    and d
                    and d.version == current["version"]
                    and d.text == result[0]
                    and d.emitted_ns <= result[1]
                    and not self._revoked
                ):
                    self.matched = d
                self._draft = None
                self._revoked = True
                self._log("final" if result else "discard", matched=bool(self.matched))
            return result

    def close(self):
        if self.stopped.is_set():
            return
        with self.lock:
            self._withdraw("stop")
        try:
            super().close()
        finally:
            self._peer_thread.join(timeout=12)
            self.peer.close()
        save(
            self.root / "drafts.json",
            {
                "schema": "skydive.speech.draft.1",
                "peer": self.peer.meta,
                "quiet_samples": QUIET,
                "rms": RMS,
                "minimum": MINIMUM,
                "events": self._events,
            },
        )
