"""Local Chinese synthesis and interruptible output on a separate audio track."""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import threading
import time
import wave
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

NAME = "vits-zh-hf-fanchen-C"
RATE = 16000
now = time.monotonic_ns


def worker():
    """Run in the existing voice interpreter, never the simulation process."""
    import numpy as np
    import sherpa_onnx as so

    path = Path(sys.argv[1])
    vits = so.OfflineTtsVitsModelConfig(
        model=str(path / (NAME + ".onnx")),
        tokens=str(path / "tokens.txt"),
        lexicon=str(path / "lexicon.txt"),
        noise_scale=0,
        noise_scale_w=0,
    )
    model = so.OfflineTtsModelConfig(vits=vits, num_threads=2)
    engine = so.OfflineTts(so.OfflineTtsConfig(model=model))
    if engine.sample_rate != RATE or engine.num_speakers <= 6:
        raise RuntimeError("Unexpected Mandarin voice model")
    for line in sys.stdin:
        sid, text = json.loads(line)
        audio = engine.generate(text, sid=sid, speed=1.0)
        data = np.rint(np.clip(np.asarray(audio.samples), -1, 1) * 32767).astype("<i2")
        sys.stdout.buffer.write(struct.pack("<I", data.nbytes) + data.tobytes())
        sys.stdout.buffer.flush()


if __name__ == "__main__":
    worker()
    raise SystemExit


from ...bench.recorder import hashfile
from ...shared.voice import voiced_offset
from ..model import Cancellation


def write_wav(path, data):
    with path.open("xb") as f, wave.open(f, "wb") as out:
        out.setparams((1, 2, RATE, 0, "NONE", "NONE"))
        out.writeframes(data)


class Synth:
    # The private contact draft has no transcript to infer a language from.
    locale = "zh-CN"

    def __init__(self):
        configured = os.getenv("STREAMRUA_TTS_DIR")
        path = Path(configured) if configured else Path(os.environ["VL"]) / NAME
        if not (path / (NAME + ".onnx")).is_file():
            raise RuntimeError("Run ./run.sh setup tts before using this voice")
        self.files = {n: hashfile(path / n) for n in (NAME + ".onnx", "tokens.txt", "lexicon.txt")}
        self.characters = frozenset(
            line.split()[0]
            for line in (path / "lexicon.txt").read_text().splitlines()
            if line.strip()
        )
        self.proc = subprocess.Popen(
            [os.environ["STREAMRUA_ASR_PY"], "-IBu", __file__, str(path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )

    def can_say(self, text):
        # This voice skips unknown tokens, including digits. Dropping part of
        # a quantity can change the meaning of an otherwise verified answer.
        return all(c in self.characters or c in " ，。！？、,.?!…" for c in text) and any(
            c in self.characters for c in text
        )

    def speak(self, text, sid=6):
        # A wedged decoder must not block playback cancellation or the arm.
        timer = threading.Timer(10, self.proc.kill)
        timer.start()
        try:
            self.proc.stdin.write((json.dumps([sid, text]) + "\n").encode())
            self.proc.stdin.flush()
            size = int.from_bytes(self.proc.stdout.read(4), "little")
            if not 0 < size <= 20 * RATE or size % 2:
                raise RuntimeError("TTS timed out or returned invalid PCM")
            data = self.proc.stdout.read(size)
            if len(data) != size or not voiced_offset(data)[1]:
                raise RuntimeError("Truncated or silent TTS response")
            return data
        finally:
            timer.cancel()

    def close(self):
        try:
            self.proc.stdin.close()
        except BrokenPipeError:
            pass
        try:
            self.proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self.proc.stdout.close()


class Device:
    """SDL queued PCM. Time estimates stop at the output device, not the room."""

    def __init__(self):
        import ctypes as c

        class Spec(c.Structure):
            _fields_ = [
                ("freq", c.c_int),
                ("format", c.c_ushort),
                ("channels", c.c_ubyte),
                ("silence", c.c_ubyte),
                ("samples", c.c_ushort),
                ("padding", c.c_ushort),
                ("size", c.c_uint),
                ("callback", c.c_void_p),
                ("userdata", c.c_void_p),
            ]

        self.lib = lib = c.CDLL("libSDL2-2.0.so.0")
        lib.SDL_GetCurrentAudioDriver.restype = c.c_char_p
        if lib.SDL_InitSubSystem(0x10):
            raise OSError("SDL audio initialization failed")
        spec = Spec(RATE, 0x8010, 1, 0, 256)  # AUDIO_S16LSB
        self.dev = lib.SDL_OpenAudioDevice(None, 0, c.byref(spec), None, 0)
        if not self.dev or lib.SDL_GetCurrentAudioDriver() in (b"dummy", b"disk"):
            self.close()
            raise OSError("No speaker output device")
        lib.SDL_PauseAudioDevice(self.dev, 0)

    def send(self, chunk):
        if self.lib.SDL_QueueAudio(self.dev, chunk, len(chunk)):
            raise OSError("SDL audio write failed")

    def queued(self):
        if self.lib.SDL_GetAudioDeviceStatus(self.dev) != 1:
            raise OSError("SDL playback stopped")
        return self.lib.SDL_GetQueuedAudioSize(self.dev)

    def clear(self):
        self.lib.SDL_ClearQueuedAudio(self.dev)

    def close(self):
        if self.dev:
            self.lib.SDL_CloseAudioDevice(self.dev)
        self.lib.SDL_QuitSubSystem(0x10)


@dataclass(frozen=True)
class Prepared:
    text: str
    chunks: tuple


class Speaker:
    """Two bounded streams per utterance. Only output-consumed PCM is archived."""

    def __init__(self, root, log, synth, mode):
        self.folder = root / "answers"
        self.folder.mkdir()
        self.log, self.synth, self.mode = log, synth, mode
        self.device = None
        if mode == "speaker":
            try:
                self.device = Device()
            except OSError as exc:
                self.mode = "record"
                log.event("audio_fallback", step=0, version=0, error=str(exc))
                print("Speaker unavailable. Recording only.", flush=True)
        self.generator = ThreadPoolExecutor(1, "tts")
        self.player = ThreadPoolExecutor(1, "playback")
        self.stop = Cancellation()
        self.status = threading.Event()
        self.jobs = deque()
        self.sequence = 0
        self.voicing = None

    @property
    def busy(self):
        return bool(self.jobs and not self.jobs[-1].done())

    @property
    def last_playback(self):
        if not self.jobs:
            return None
        job = self.jobs[-1]
        if not job.done():
            return {"output": self.mode, "pending": True}
        if job.cancelled() or job.exception():
            return {"output": self.mode, "error": True}
        return job.result()

    def can_say(self, text):
        return self.synth.can_say(text)

    def cancel_status(self):
        self.status.set()
        self.status = threading.Event()

    def cancel(self):
        self.cancel_status()
        self.stop.set()
        self.stop = Cancellation()

    def prepare(self, text, token):
        """Synthesis only. No playback queue, caption, event or file."""
        if token.is_set() or not self.can_say(text):
            return None
        return self._render(text, token)

    def _render(self, text, token):
        def render(part):
            if not token.is_set():
                return self.synth.speak(part)

        parts = text.replace("，", "，\n").splitlines()
        return Prepared(text, tuple(self.generator.submit(render, part) for part in parts))

    def say(self, text, *, turn_id, version, step, kind, prepared=None, **evidence):
        if prepared is not None and prepared.text != text:
            raise ValueError("Audio and verified utterance differ")
        while self.jobs and self.jobs[0].done():
            self.jobs.popleft().result()
        self.sequence += 1
        fields = {
            "reply_id": self.sequence,
            "turn_id": turn_id,
            "version": version,
            "step": step,
            "kind": kind,
            "output": self.mode,
        }
        self.log.event("caption", text=text, evidence=evidence, **fields)
        print("Robot", text, flush=True)
        if kind != "wait":
            self.cancel_status()
        token = self.status if kind == "wait" else self.stop

        # Synthesize the next clause while the first is playing.
        chunks = (prepared or self._render(text, token)).chunks
        self.jobs.append(self.player.submit(self._play, token, self.stop, fields, chunks))

    def _play(self, token, barge_in, fields, chunks):
        data = bytearray()
        intervals = []
        error = None
        completed = 0
        voiced = False
        stopped = None
        try:
            for job in chunks:
                if token.is_set():
                    break
                pcm = job.result()
                if token.is_set() or pcm is None:
                    break
                # Discard queued status messages immediately. Once a short
                # clause has started, finish it unless the user speaks.
                stop = barge_in if fields["kind"] == "wait" and len(pcm) <= 3 * RATE else token
                if not intervals:
                    self.log.event("tts_ready", **fields)
                offset, audible = voiced_offset(pcm)
                start = now()
                sent = 0
                while sent < len(pcm) and not stop.is_set():
                    packet = pcm[sent : sent + 640]  # 20 ms
                    if self.device:
                        self.device.send(packet)
                    sent += len(packet)
                    stop.wait(max(0, (start - now()) / 1e9 + sent / (2 * RATE)))
                    if audible and not voiced:
                        consumed = sent - (self.device.queued() if self.device else 0)
                        stamp = start + offset * 1_000_000_000 // RATE
                        if consumed > offset * 2 and now() >= stamp:
                            # Observers can react to output, never to a draft or to
                            # a clip that was cancelled during synthesis/silence.
                            self.voicing = (fields["turn_id"], fields["reply_id"], stamp)
                            self.log.event("voiced", first_ns=stamp, **fields)
                            voiced = True
                if self.device:
                    while self.device.queued() and not stop.is_set():
                        if now() - start > 12_000_000_000:
                            raise TimeoutError("Audio device stalled")
                        stop.wait(0.005)
                    sent -= self.device.queued()
                    self.device.clear()
                else:
                    sent = min(sent, int((now() - start) * RATE / 1e9) * 2)
                if sent > 0:
                    data.extend(pcm[:sent])
                    intervals.append([start, now(), sent // 2])
                if sent == len(pcm):
                    completed += 1
                elif stop is barge_in and stop.is_set():
                    # Record only a signal that actually truncated this clause.
                    # A late cancellation after playback cannot explain its end.
                    stopped = getattr(stop, "signal_ns", None)
        except (OSError, RuntimeError, ValueError) as exc:
            error = str(exc)[:200]
            if self.device:
                self.device.clear()
        if data:
            write_wav(self.folder / f"{fields['reply_id']}.wav", data)
        cancelled = (token.is_set() or stopped is not None) and completed < len(chunks)
        self.log.event(
            "playback",
            **fields,
            intervals=intervals,
            samples=len(data) // 2,
            completed_clauses=completed,
            cancelled=cancelled,
            stop_signal_ns=stopped,
            error=error,
        )
        return {
            "output": fields["output"],
            "samples": len(data) // 2,
            "cancelled": cancelled,
            "error": bool(error),
        }

    def close(self):
        self.generator.shutdown()
        self.player.shutdown()
        if self.device:
            self.device.close()
        for job in self.jobs:
            job.result()
