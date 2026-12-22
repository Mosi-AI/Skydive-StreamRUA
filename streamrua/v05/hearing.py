"""Arrival-paced PCM. There is no filename, reference text or file length in a policy query."""

from __future__ import annotations

import hashlib
import queue
import threading
import time
import wave
from dataclasses import dataclass
from pathlib import Path

from ..actions.speech import RATE, Recognizer, read_pcm
from ..bench.recorder import save
from ..shared.voice import voiced_offset

now = time.monotonic_ns
PACKET = 2 * (RATE // 25)  # 40 ms


@dataclass(frozen=True)
class Heard:
    kind: str
    version: int
    ns: int
    samples: int
    text: str = ""
    onset: int = 0


class Inbox:
    """Thread-safe live input. An ASR can signal onset before the transcript arrives.

    The producer owns utterance numbering. Only the physics owner consumes packets.
    Use submit for text, or begin and finish for a streaming recognizer.
    """

    def __init__(self):
        self._updates = queue.SimpleQueue()
        self._lock = threading.RLock()
        self._turn = 0
        self._onset = None

    def begin(self):
        with self._lock:
            if self._onset is not None:
                raise ValueError("An utterance is already open")
            self._turn += 1
            self._onset = now()
            self._updates.put(Heard("speech", self._turn, self._onset, 0))
            self._updates.put(
                Heard("onset", self._turn, self._onset, 0, onset=self._onset)
            )
            return self._turn

    def finish(self, turn, text):
        with self._lock:
            if self._onset is None or turn != self._turn:
                raise ValueError("No matching utterance")
            if not isinstance(text, str) or not text.strip():
                raise ValueError("Empty transcript")
            self._updates.put(Heard("final", turn, now(), 0, text, self._onset))
            self._onset = None

    def submit(self, text):
        with self._lock:
            if not isinstance(text, str) or not text.strip():
                raise ValueError("Empty transcript")
            turn = self.begin()
            self.finish(turn, text)
            return turn

    def poll(self):
        while True:
            try:
                packet = self._updates.get_nowait()
            except queue.Empty:
                return
            yield packet


class Listener:
    """Isolate audio pacing and the streaming recognizer from blocking physics calls."""

    def __init__(self, root, factory=Recognizer):
        self.path = Path(root) / "audio"
        self.path.mkdir()
        self.asr = factory()
        save(self.path / "model.json", self.asr.meta)
        self.updates = queue.SimpleQueue()
        self.stopping = threading.Event()
        self.task = None
        self.failure = None
        self.onset = 0
        self.latest = 0
        self.cancel_token = None
        self.signal_ns = None

    @property
    def leading_silence(self):
        return self.task is not None and self.task.is_alive() and not self.onset

    def play(self, version, path, *, cancel=None):
        if self.task is not None and self.task.is_alive():
            raise RuntimeError("One utterance is active")
        if version != self.latest + 1 or self.stopping.is_set():
            raise ValueError("Invalid utterance order")
        self.latest = version
        self.cancel_token = cancel
        self.signal_ns = None
        self.onset = 0
        self.task = threading.Thread(
            target=self._source, args=(version, path), name="speech", daemon=True
        )
        self.task.start()

    def _source(self, version, path):
        try:
            data = read_pcm(path)
            self._consume(version, data)
        except BaseException as e:  # noqa: BLE001 - propagate audio worker failures to the owner
            self.failure = e

    def _consume(self, version, data):
        played = bytearray()
        packets = []
        previous = ""
        epoch = now()
        self.updates.put(Heard("speech", version, epoch, 0))
        for i in range(0, len(data), PACKET):
            part = data[i : i + PACKET]
            due = epoch + (i + len(part)) * 1_000_000_000 // (RATE * 2)
            if self.stopping.wait(max(0.0, (due - now()) / 1e9)):
                return
            delivered = now()
            played.extend(part)
            n = len(played) // 2
            if not self.onset and voiced_offset(part)[1]:
                self.onset = delivered
                # No renderer lock here. Stop decode even when the simulation
                # owner is still completing a control interval.
                if self.cancel_token is not None:
                    self.cancel_token.set()
                    self.signal_ns = (
                        getattr(self.cancel_token, "signal_ns", None) or now()
                    )
                self.updates.put(Heard("onset", version, delivered, n, onset=delivered))
            text = self.asr.accept(part)
            produced = now()
            packets.append(
                {
                    "ns": delivered,
                    "samples": len(part) // 2,
                    "partial": text,
                    "ready": produced,
                }
            )
            if text and text != previous and self.onset:
                self.updates.put(
                    Heard("partial", version, produced, n, text, self.onset)
                )
            previous = text
        final = self.asr.accept(b"")
        stamp = now()
        if (
            not self.onset
            or not final.strip()
            or not final.isprintable()
            or len(final) > 400
        ):
            raise ValueError("No usable recognized utterance")
        result = Heard("final", version, stamp, len(played) // 2, final, self.onset)
        self.updates.put(result)
        with (
            (self.path / f"{version}.wav").open("xb") as dest,
            wave.open(dest, "wb") as out,
        ):
            out.setparams((1, 2, RATE, 0, "NONE", "NONE"))
            out.writeframes(played)
        save(
            self.path / f"{version}.json",
            {
                "start_ns": epoch,
                "onset_ns": self.onset,
                "stop_signal_ns": self.signal_ns,
                "final_ns": stamp,
                "text": final,
                "samples": result.samples,
                "packets": packets,
                "pcm_sha256": hashlib.sha256(played).hexdigest(),
            },
        )

    def poll(self):
        if self.failure:
            raise self.failure
        while True:
            try:
                yield self.updates.get_nowait()
            except queue.Empty:
                return

    def close(self):
        self.stopping.set()
        if self.task:
            self.task.join(timeout=12)
        self.asr.close()
        if self.failure:
            raise self.failure
