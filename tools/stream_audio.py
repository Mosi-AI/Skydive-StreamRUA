"""Carry the exact two 16 kHz ASR inputs into the movie, at original speed."""

from __future__ import annotations

import subprocess
import wave
from hashlib import sha256
from pathlib import Path

import av
import imageio_ffmpeg
import numpy as np

from streamrua.camera.audit import require
from streamrua.camera.mixed import CLIPS, FOLDER

RATE = 16000


def samples(timeline):
    for cue, (name, digest) in zip(timeline["speech"], CLIPS.values(), strict=True):
        path = FOLDER / name
        require(
            sha256(path.read_bytes()).hexdigest() == digest, "Wrong recognizer input"
        )
        with wave.open(str(path)) as src:
            require(
                (src.getframerate(), src.getnchannels(), src.getsampwidth())
                == (RATE, 1, 2),
                "Unrecognized PCM",
            )
            raw = np.frombuffer(src.readframes(src.getnframes()), dtype="<i2")
        yield cue["at"] * 16, raw


def track(timeline):
    audio = np.zeros(timeline["duration"] * 16, dtype="<i2")
    for start, clip in samples(timeline):
        audio[start : start + len(clip)] = clip
    return audio


def mux(video, output, timeline):
    # Do not normalize, time-stretch, replace, or insert any other sound.
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-loglevel",
            "error",
            "-nostdin",
            "-n",
            "-i",
            str(video),
            "-f",
            "s16le",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-i",
            "pipe:0",
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-ar",
            "48000",
            "-b:a",
            "112k",
            "-threads",
            "2",
            "-movflags",
            "+faststart",
            str(output),
        ],
        input=track(timeline).tobytes(),
        check=True,
    )


def inspect(path: Path, timeline):
    with av.open(str(path)) as src:
        require(
            len(src.streams.audio) == 1 and src.streams.audio[0].rate == 48000,
            "Audio format",
        )
        collected = []
        total = 0
        for frame in src.decode(audio=0):
            require(frame.time_base * frame.pts * 48000 == total, "Audio packet clock")
            collected.append(frame.to_ndarray().flatten())
            total += frame.samples
    signal = np.concatenate(collected)
    length = timeline["duration"] * 48
    require(length <= len(signal) < length + 1024, "Audio duration")
    silent = np.ones(length, dtype=bool)
    correlations = []
    for start, pcm in samples(timeline):
        start *= 3
        end = start + len(pcm) * 3
        observed = signal[start:end:3]
        c = float(np.corrcoef(observed, pcm)[0, 1])
        require(c > 0.975, "Wrong speech or timestamp")
        correlations.append(round(c, 5))
        silent[start - 2400 : end + 2400] = False
    require(
        np.max(np.abs(signal[:length][silent])) < 0.001,
        "Unexpected sound outside speech",
    )
    return {
        "sample_rate": 48000,
        "synthetic": True,
        "source": "ASR input",
        "spoken_cues": 2,
        "starts_ms": [s["at"] for s in timeline["speech"]],
        "correlations": correlations,
    }
