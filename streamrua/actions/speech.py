"""Local streaming speech input. Only committed recognizer text may create a request."""

from __future__ import annotations

import hashlib
import json
import os
import queue
import select
import struct
import subprocess
import threading
import time
import wave
from pathlib import Path

from ..bench.recorder import hashfile, save

now = time.monotonic_ns
BASE = Path(__file__).resolve().parents[2]
CLIPS = BASE / "docs/data/voice-v03"
SOURCES = ("voice_fixture", "microphone")
RATE = 16000
# These instructions never contain a target, coordinates, wrist pose or gripper action.
_TASKS = {
    "libero": "Pick up the requested carton, carry it into the basket, release it there, and withdraw the open gripper clear of the basket. Leave the other carton untouched.",
    "robotwin": "Lift the requested cube by at least 80 mm and keep it raised between both fingers for the final 0.5 seconds. Leave the other cube untouched.",
    "robodojo": "Pick up the requested object and lift it more than 10 cm from its starting height without lifting anything else.",
}


def spoken_instruction(scene, text):
    """The task context is common to every utterance in the scene, including live edits."""
    return f"{text}。 {_TASKS[scene]}"


def fixture(config, label, version):
    """Select a *recording* for a scripted user, never an action or a model answer."""
    scene = config["scene"]
    names = {
        "libero": ("juice", "milk-first"),
        "robotwin": ("green", "red"),
        "robodojo": ("bottle", "car"),
    }[scene]
    flip = config["seed"] % 2 and config.get("backend") != "isaac"
    name = names["AB".index(label) ^ int(flip)]
    if scene == "libero" and version > 1:
        if name == "juice" and config["case"] == "recall":
            return "juice-again"
        return "juice-edit" if name == "juice" else "milk"
    return name


def read_pcm(path):
    with wave.open(str(path), "rb") as f:
        if (f.getnchannels(), f.getframerate(), f.getsampwidth()) != (1, RATE, 2):
            raise ValueError("Expected mono PCM16 at 16 kHz")
        if not 0 < f.getnframes() <= 30 * RATE:
            raise ValueError("Speech duration must be in (0, 30] s")
        samples = f.readframes(f.getnframes())
        if len(samples) != f.getnframes() * 2:
            raise ValueError("Truncated speech audio")
        return samples


class Recognizer:
    """Same CPU Zipformer process as the streaming console. No network ASR."""

    def __init__(self, *, model_dir=None, tuning=None):
        args = []
        if tuning is not None:
            if (
                type(tuning) is not dict
                or set(tuning) != {"threads", "tail_samples"}
                or any(type(v) is not int for v in tuning.values())
                or tuning["threads"] not in (1, 2, 4)
                or not 3200 <= tuning["tail_samples"] <= 11000
            ):
                raise ValueError("Invalid ASR tuning")
            args = ["--v04-tuning", str(tuning["threads"]), str(tuning["tail_samples"])]
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        env["CUDA_VISIBLE_DEVICES"] = ""
        home = Path(env.get("STREAMRUA_HOME", BASE / ".local"))
        engine = Path(env.get("STREAMRUA_ASR_PY", home / "voice/bin/python"))
        folder = Path(
            model_dir
            or env.get(
                "STREAMRUA_ASR_DIR",
                home / "sherpa-onnx-streaming-zipformer-zh-int8-2025-06-30",
            )
        )
        if not engine.is_file() or not folder.is_dir():
            raise RuntimeError("Missing local recognizer. Run ./run.sh setup voice")
        env["STREAMRUA_ASR_DIR"] = str(folder)
        files = ("encoder.int8.onnx", "joiner.int8.onnx", "decoder.onnx", "tokens.txt")
        digests = {f: hashfile(folder / f) for f in files}
        self.proc = subprocess.Popen(
            [str(engine), "-Bu", str(BASE / "streamrua/asr.py"), *args],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env=env,
        )
        try:
            meta = self.read(60)
            if meta.get("ready") is not True or meta.get("tuning") != tuning:
                raise RuntimeError("Speech recognizer failed to initialize")
            self.meta = {
                **meta,
                "model": folder.name,
                "files": digests,
                "decoding": "greedy_search",
                "rate": RATE,
                "provider": "cpu",
            }
        except BaseException:
            self.close()
            raise

    def read(self, timeout):
        if not select.select([self.proc.stdout], [], [], timeout)[0]:
            raise TimeoutError("Speech recognizer timed out")
        return json.loads(self.proc.stdout.readline())

    def accept(self, data):
        self.proc.stdin.write(struct.pack("<I", len(data)) + data)
        self.proc.stdin.flush()
        return self.read(10)["text"]

    def close(self):
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=5)
        except (BrokenPipeError, subprocess.TimeoutExpired):
            self.proc.kill()
            self.proc.wait()
        finally:
            self.proc.stdout.close()


class Speech:
    """Feed queued PCM to ASR off the physics thread, one utterance at a time."""

    def __init__(self, session, *, recognizer_factory=None):
        self.session = session
        self.root = session.log.root
        self.root.joinpath("speech").mkdir()
        self.lock = threading.RLock()
        self.chunks = queue.Queue(512)
        self.stopped = threading.Event()
        self.subtitle = ""
        self.error = self.active = self.sender = None
        self.records = []
        self.recognizer = (recognizer_factory or Recognizer)()
        self.worker = threading.Thread(target=self._run, daemon=True)
        self.worker.start()

    @property
    def listening(self):
        return self.active is not None

    def start(self, uid, expected=None, *, clip=None):
        with self.lock:
            if type(uid) is not str or not uid.isprintable() or not uid.strip():
                raise ValueError("Invalid recording ID")
            if self.active or self.stopped.is_set() or self.error is not None:
                raise ValueError("Speech input busy")
            if (
                self.session.locked
                or type(expected) is not int
                or expected < 0
                or expected != self.session.version
            ):
                raise ValueError("Late or obsolete voice input")
            self.subtitle = ""
            self.active = {
                "uid": uid,
                "version": expected + 1,
                "clip": clip,
                "start": now(),
                "parts": [],
                "chunks": [],
                "raw": bytearray(),
                "end": None,
            }

    def feed(self, uid, index, data):
        with self.lock:
            rec = self.active
            if (
                not rec
                or type(uid) is not str
                or uid != rec["uid"]
                or rec["end"] is not None
                or self.stopped.is_set()
                or self.error is not None
            ):
                raise ValueError("Unknown or completed recording")
            if type(data) is not bytes:
                raise ValueError("Expected PCM bytes")
            n = len(data)
            if (
                n % 2
                or n > RATE * 2
                or len(rec["raw"]) + n > 60 * RATE
                or type(index) is not int
                or index != len(rec["chunks"])
                or (n and index >= 1500)
            ):
                raise ValueError("Invalid or out-of-order speech packet")
            at = now()
            try:
                self.chunks.put_nowait((rec, data))
            except queue.Full as exc:
                raise RuntimeError("Speech input queue is full") from exc
            if n:
                rec["raw"].extend(data)
                rec["chunks"].append({"at": at, "samples": n // 2})
            else:
                rec["end"] = at

    def _replace_pending(self, job):
        # All producers hold self.lock and only one recording can own the queue.
        # Free a slot even when ASR is blocked on a packet it has already taken.
        while True:
            try:
                self.chunks.get_nowait()
            except queue.Empty:
                break
        self.chunks.put_nowait(job)

    def _cancel(self, rec):
        rec["cancelled"] = True
        rec["end"] = now()
        self.subtitle = ""
        self._replace_pending((rec, b""))

    def cancel(self, uid):
        with self.lock:
            rec = self.active
            if rec and type(uid) is str and uid == rec["uid"] and rec["end"] is None:
                self._cancel(rec)

    def play(self, label):
        version = self.session.version
        clip = fixture(vars(self.session.opts), label, version + 1)
        raw = read_pcm(CLIPS / (clip + ".wav"))
        self._play_pcm(clip, raw, version, packet_bytes=3200)

    def _play_pcm(self, clip, raw, version, *, packet_bytes):
        uid = f"fixture-{version + 1}"

        def send_packet(index, data):
            with self.lock:
                if self.active is not rec or rec.get("cancelled"):
                    return False
                self.feed(uid, index, data)
                return True

        def send():
            try:
                for index, pos in enumerate(range(0, len(raw), packet_bytes)):
                    part = raw[pos : pos + packet_bytes]
                    deadline = start + (pos + len(part)) * 1_000_000_000 // (2 * RATE)
                    if self.stopped.wait(max(0, (deadline - now()) / 1e9)):
                        return
                    if not send_packet(index, part):
                        return
                send_packet(index + 1, b"")
            except Exception as exc:  # noqa: BLE001 - surface producer errors on the simulation thread
                with self.lock:
                    if (
                        self.active is rec
                        and not rec.get("cancelled")
                        and not self.error
                    ):
                        self.error = exc

        with self.lock:
            self.start(uid, expected=version, clip=clip)
            rec = self.active
            start = rec["start"]
            self.sender = threading.Thread(target=send, daemon=True)
            self.sender.start()

    def _run(self):
        try:
            while (job := self.chunks.get()) is not None:
                rec, data = job
                text = self.recognizer.accept(data)
                with self.lock:
                    if rec is not self.active:
                        continue
                    if rec.get("cancelled"):
                        text = ""
                    elif type(text) is not str:
                        rec["invalid"] = True
                        if data:
                            self._cancel(rec)
                            continue
                        text = ""
                    if not data:
                        rec["final"] = now()
                        rec["text"] = text
                    elif text and text != self.subtitle:
                        self.subtitle = text
                        rec["parts"].append({"at": now(), "text": text})
        except Exception as exc:  # noqa: BLE001 - propagate every ASR worker failure through poll()
            with self.lock:
                if not self.stopped.is_set():
                    self.error = exc

    def poll(self):
        with self.lock:
            if self.stopped.is_set():
                return None
            if self.error is not None:
                self.active = None
                self.subtitle = ""
                raise RuntimeError("Streaming ASR failed") from self.error
            rec = self.active
            if not rec:
                return None
            if rec["end"] is None and now() - rec["start"] > 32_000_000_000:
                self._cancel(rec)
            if "final" not in rec:
                return None
            self.active = None
            if rec.get("invalid"):
                self.subtitle = ""
                raise RuntimeError("Invalid ASR text")
            if rec.get("cancelled") or not rec["text"] or not rec["raw"]:
                self.subtitle = ""
                if rec["clip"]:
                    raise RuntimeError("Empty voice input")
                return None
            if rec["version"] != self.session.version + 1 or self.session.locked:
                self.subtitle = ""
                return None
            self.subtitle = rec["text"]
            self.records.append(rec)
            return rec["text"], rec["final"]

    def close(self):
        with self.lock:
            if self.stopped.is_set():
                return
            self.stopped.set()
            self.active = None
            self.subtitle = ""
            self._replace_pending(None)
        if self.sender:
            self.sender.join(timeout=2)
        try:
            self.worker.join(timeout=12)
        finally:
            self.recognizer.close()
        # Write PCM and its ledger after control has stopped. Microphone inputs stay local.
        for rec in self.records:
            rec.pop("uid")
            rec["file"] = f"speech/{rec['version']:02d}.wav"
            path = self.root / rec["file"]
            with wave.open(str(path), "wb") as f:
                f.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
                raw = rec.pop("raw")
                f.writeframes(raw)
            rec["sha256"] = hashfile(path)
            rec["pcm_sha256"] = hashlib.sha256(raw).hexdigest()
        save(
            self.root / "speech.json",
            {
                "schema": 1,
                "recognizer": self.recognizer.meta,
                "utterances": self.records,
            },
        )
