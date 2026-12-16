"""Push-to-talk and fixture playback share exactly one streaming recognizer."""

import hashlib
import json
import os
import queue
import select
import struct
import subprocess
import threading
import traceback
import uuid
import wave
from pathlib import Path

from .evidence import now


DEFAULT_FIXTURE = "3261808925c5c50cfa468705ce1880824f34c352def6fd5180cee11993fd5689"


def check_fixture(path, expected=DEFAULT_FIXTURE):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("Unexpected audio fixture")
    with wave.open(str(path), "rb") as f:
        if (f.getnchannels(), f.getframerate(), f.getsampwidth()) != (1, 16000, 2):
            raise ValueError("Fixture must be 16 kHz mono PCM16")


class Voice:
    def __init__(self, gate):
        self.g = gate
        self.lock = threading.Lock()
        self.chunks = queue.Queue()
        self.uid = None
        self.stop = threading.Event()
        self.playback = None
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        env["CUDA_VISIBLE_DEVICES"] = ""
        self.proc = subprocess.Popen(
            [env["STREAMRUA_ASR_PY"], "-Bu", str(Path(__file__).with_name("asr.py"))],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env=env,
        )
        try:
            gate.log.event("asr_ready", **self.read(60))
        except BaseException:
            self.proc.terminate()
            self.proc.wait()
            raise
        self.worker = threading.Thread(target=self.run, daemon=True)
        self.worker.start()

    def read(self, timeout):
        if not select.select([self.proc.stdout], [], [], timeout)[0]:
            raise TimeoutError("ASR did not respond")
        return json.loads(self.proc.stdout.readline())

    def start(self, uid, expected=None):
        with self.lock:
            if self.uid:
                raise ValueError("Recording in progress")
            self.g.begin_audio(uid, expected=expected)
            self.uid = uid
            self.total = 0
            self.index = 0

    def feed(self, uid, i, data):
        with self.lock:
            if (
                not uid
                or self.uid != uid
                or i != self.index
                or len(data) % 2
                or len(data) > 32000
            ):
                raise ValueError("Unknown utterance or out-of-order PCM")
            self.total += len(data)
            self.index += 1
            if self.total > 32000 * 30:
                self.uid = None
                self.chunks.put((uid, b"", True))
                raise ValueError("Voice limit is 30 s")
            if not data:
                self.uid = None
                self.g.log.event(
                    "voice_end",
                    step=self.g.step,
                    utterance=uid,
                    audio_ms=self.total / 32,
                    chunks=i,
                )
            self.chunks.put((uid, data, False))

    def cancel(self, uid):
        with self.lock:
            if not uid or uid != self.uid:
                return
            self.uid = None
            self.chunks.put((uid, b"", True))

    def play(self, path, *, expected=DEFAULT_FIXTURE):
        check_fixture(path, expected)
        uid = uuid.uuid4().hex
        if expected != DEFAULT_FIXTURE:
            self.g.log.event(
                "voice_fixture", utterance=uid, step=self.g.step, sha256=expected
            )
        self.start(uid)

        def send():
            try:
                with wave.open(str(path), "rb") as f:
                    start = now()
                    i = 0
                    while data := f.readframes(1600):
                        deadline = start + round(1e9 * f.tell() / 16000)
                        if self.stop.wait(max(0, (deadline - now()) / 1e9)):
                            return
                        self.feed(uid, i, data)
                        i += 1
                    self.feed(uid, i, b"")
            except Exception:
                self.fail()

        self.playback = threading.Thread(target=send, daemon=True)
        self.playback.start()

    def fail(self):
        with self.g.cv:
            self.g.error = traceback.format_exc()
            self.g.cv.notify_all()

    def run(self):
        last = ""
        try:
            while (chunk := self.chunks.get()) is not None:
                uid, data, cancel = chunk
                self.proc.stdin.write(struct.pack("<I", len(data)) + data)
                self.proc.stdin.flush()
                text = self.read(8)["text"]
                if cancel:
                    with self.g.cv:
                        if self.g.spoken and self.g.spoken[0] == uid:
                            self.g.spoken = None
                            self.g.subtitle = ""
                        self.g.log.event("voice_cancel", utterance=uid)
                elif not data or text != last:
                    self.g.transcript(uid, text, final=not data)
                last = text if data else ""
        except Exception:
            self.fail()

    def close(self):
        self.stop.set()
        if self.playback:
            self.playback.join()
        self.chunks.put(None)
        self.worker.join()
        self.proc.stdin.close()
        try:
            self.proc.wait(10)
        except subprocess.TimeoutExpired:
            self.proc.terminate()
            self.proc.wait(5)
        self.proc.stdout.close()
