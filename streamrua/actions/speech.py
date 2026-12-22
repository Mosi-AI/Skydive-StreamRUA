"""Local streaming speech input. Only committed recognizer text may create a request."""

from __future__ import annotations

import json
import os
import select
import struct
import subprocess
import wave
from pathlib import Path

from ..bench.recorder import hashfile

BASE = Path(__file__).resolve().parents[2]
RATE = 16000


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
            raise RuntimeError("Missing local recognizer. Run ./run.sh setup speech")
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
