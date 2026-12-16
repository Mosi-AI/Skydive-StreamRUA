"""Cross-check current film clocks, original ASR WAVs and decoded AAC.

The release gate must work with Python's standard library before setup.
Only the playback pass imports the decoder and numerical dependencies.
"""

from __future__ import annotations

import io
import json
import re
import wave
from hashlib import sha256
from itertools import pairwise

from tools.check_pairs import require

RATE = 16000
VOICE_PATH = re.compile(r"data/voice-v03/[\w-][\w.-]*\.wav")
DIGEST = re.compile(r"[0-9a-f]{64}")
SCENES = ("libero", "robotwin", "robodojo")
CAMERAS = {"camera-stream", "camera-stream-real", "camera-9b"}
MIN_CORRELATION = 0.975
MAX_ERROR = 0.15
MAX_GAIN_ERROR = 0.05
MAX_SILENCE = 0.001


def pcm(docs, cue):
    """Read exactly the hashed bytes. No arbitrary paths or implicit conversion."""
    name = cue["path"]
    require(isinstance(name, str) and VOICE_PATH.fullmatch(name), "Invalid ASR path")
    path = docs / name
    require(path.resolve() == docs.resolve() / name, "Linked ASR input")
    data = path.read_bytes()
    require(sha256(data).hexdigest() == cue["sha256"], name + " ASR digest")
    with wave.open(io.BytesIO(data)) as src:
        require(
            (src.getframerate(), src.getsampwidth(), src.getnchannels()) == (RATE, 2, 1)
            and src.getcomptype() == "NONE",
            name + " must be 16 kHz mono PCM16",
        )
        n = src.getnframes()
        raw = src.readframes(n)
        require(n and len(raw) == n * 2 and any(raw), name + " empty or truncated")
    return raw


def pairs(movies):
    bases = {k.removesuffix("-en") for k in movies if k.startswith("camera-")}
    require(CAMERAS <= bases, "Missing current camera film")
    for base in sorted(bases):
        require(
            re.fullmatch(r"camera-[a-z0-9]+(?:-[a-z0-9]+)*", base)
            and not base.endswith("-en"),
            "Invalid camera film name",
        )
        yield base, base + "-en"
    for scene in SCENES:
        yield f"bench-{scene}-zh", f"bench-{scene}-en"


def current_films(docs):
    """Public timing and provenance for both languages of every new film."""
    data = docs / "data"
    index = json.loads((data / "current-films.json").read_text(encoding="utf8"))
    bench = json.loads((data / "bench-timing.json").read_text(encoding="utf8"))
    require(type(index["schema"]) is int and index["schema"] == 1, "Film schema")
    movies = index["movies"]
    require(isinstance(movies, dict), "Film index")
    editions = list(pairs(movies))
    require(
        set(movies) == {k for pair in editions for k in pair}, "Film language pairs"
    )
    for name, spec in movies.items():
        pts = spec["pts_ms"]
        require(
            isinstance(pts, list)
            and len(pts) >= 2
            and pts[0] == 0
            and all(type(t) is int for t in pts)
            and all(a < b for a, b in pairwise(pts)),
            name + " presentation timestamps",
        )
        require(
            isinstance(spec["recording"], str)
            and spec["recording"].strip()
            and isinstance(spec["source_camera_sha256"], str)
            and DIGEST.fullmatch(spec["source_camera_sha256"])
            and spec["mode"] in ("guided", "host"),
            name + " recording or mode",
        )
        require(isinstance(spec["audio"], list) and spec["audio"], name + " ASR cues")
        end = 0
        for cue in spec["audio"]:
            start = cue["start_ms"]
            require(type(start) is int and end <= start * 16, name + " ASR cue order")
            end = start * 16 + len(pcm(docs, cue)) // 2
        if "duration_ms" in spec:
            # PTS lists contain only displayed frames. The exclusive end, when
            # supplied, is the end of the final frame, never one more picture.
            duration = spec["duration_ms"]
            require(
                type(duration) is int and duration > pts[-1] and end <= duration * 16,
                name + " film duration",
            )
    for zh, en in editions:
        for key in ("pts_ms", "recording", "source_camera_sha256", "mode", "audio"):
            require(movies[zh][key] == movies[en][key], zh + " bilingual " + key)
        require(
            movies[zh].get("duration_ms") == movies[en].get("duration_ms"),
            zh + " bilingual duration",
        )
    # Edits and takeovers are physics ticks. An editorial film may contain
    # holds, cuts and multiple frames per tick, with a completely separate clock.
    for scene in SCENES:
        clip = bench[scene]
        film = movies[f"bench-{scene}-zh"]
        require(
            clip["source_camera_sha256"] == film["source_camera_sha256"]
            and all(type(clip[k]) is int for k in ("steps", "edit", "takeover"))
            and 0 < clip["edit"] < clip["takeover"] <= clip["steps"],
            scene + " physics ticks or source",
        )
    return movies


def identity(spec, digest):
    times = json.dumps(spec["pts_ms"], separators=(",", ":")).encode()
    return {
        "sha256": digest,
        "pts_sha256": sha256(times).hexdigest(),
        "recording": spec["recording"],
        "source_camera_sha256": spec["source_camera_sha256"],
        "mode": spec["mode"],
    }


def speech(spec):
    return {
        "source": "ASR input",
        "synthetic": True,
        "codec": "aac",
        "channels": 1,
        "source_sample_rate": RATE,
        "spoken_cues": len(spec["audio"]),
        "starts_ms": [c["start_ms"] for c in spec["audio"]],
        "paths": [c["path"] for c in spec["audio"]],
        "source_sha256": [c["sha256"] for c in spec["audio"]],
    }


def check_report(current, films, manifest):
    """Reject a stale report even when the new media has the same frame count."""
    for name, spec in current.items():
        require(name in films and name + ".mp4" in manifest, name + " missing movie")
        movie = films[name]
        evidence = identity(spec, manifest[name + ".mp4"])
        require(
            all(movie.get(k) == v for k, v in evidence.items())
            and movie["frames"] == len(spec["pts_ms"])
            and movie["last_pts_ms"] == spec["pts_ms"][-1]
            and movie["duration_ms"] > movie["last_pts_ms"]
            and (
                "duration_ms" not in spec or movie["duration_ms"] == spec["duration_ms"]
            ),
            name + " playback source or timing",
        )
        audio = movie["audio"]
        require(
            isinstance(audio, dict)
            and all(audio.get(k) == v for k, v in speech(spec).items())
            and audio["sample_rate"] in (16000, 32000, 44100, 48000)
            and len(audio["correlations"])
            == len(audio["relative_errors"])
            == len(spec["audio"])
            and all(MIN_CORRELATION < c <= 1 for c in audio["correlations"])
            and all(0 <= e < MAX_ERROR for e in audio["relative_errors"])
            and len(audio["gains"]) == len(spec["audio"])
            and all(abs(g - 1) < MAX_GAIN_ERROR for g in audio["gains"])
            and 0 <= audio["silence_peak"] < MAX_SILENCE,
            name + " ASR verification",
        )
    for zh, en in pairs(current):
        require(
            films[zh]["size"] == films[en]["size"]
            and films[zh]["duration_ms"] == films[en]["duration_ms"],
            zh + " bilingual frame size or duration",
        )


def inspect(path, spec):
    """Compare every speech interval at its declared start, without fitting a lag."""
    import av
    import numpy as np

    with av.open(str(path)) as src:
        require(
            len(src.streams.audio) == len(src.streams.video) == 1, path.name + " tracks"
        )
        stream = src.streams.audio[0]
        video = src.streams.video[0]
        rate = stream.rate
        require(
            stream.codec_context.name == "aac"
            and stream.channels == 1
            and rate in (16000, 32000, 44100, 48000),
            path.name + " expected mono AAC",
        )
        chunks = []
        total = 0
        for frame in src.decode(audio=0):
            require(
                frame.pts is not None and frame.pts * frame.time_base * rate == total,
                path.name + " AAC clock",
            )
            chunks.append(frame.to_ndarray().ravel())
            total += frame.samples
        # AAC pads the last packet. MP4 edit lists can trim that padding on playback.
        video_end = video.duration * video.time_base
        audio_end = stream.duration * stream.time_base
        if "duration_ms" in spec:
            require(
                video_end * 1000 == spec["duration_ms"], path.name + " film duration"
            )
        require(
            chunks
            and abs(audio_end - video_end) * rate <= 1024 + rate // 1000
            and -rate // 1000 <= total - audio_end * rate < 1024 + rate // 1000,
            path.name + " audio duration",
        )

    signal = np.concatenate(chunks)
    reference = np.zeros((total * RATE + rate - 1) // rate, dtype="<i2")
    spans = []
    for cue in spec["audio"]:
        raw = np.frombuffer(pcm(path.parent.parent, cue), dtype="<i2")
        start = cue["start_ms"] * 16
        end = start + len(raw)
        require(
            end <= len(reference) and end <= min(audio_end, video_end) * RATE,
            path.name + " truncated ASR input",
        )
        reference[start:end] = raw
        spans.append((round(start * rate / RATE), round(end * rate / RATE)))

    # Compare at the decoded rate, including any energy above the WAV bandwidth.
    source = av.AudioFrame.from_ndarray(reference[None, :], format="s16", layout="mono")
    source.sample_rate = RATE
    converter = av.AudioResampler(format="fltp", layout="mono", rate=rate)
    frames = converter.resample(source) + converter.resample(None)
    target = np.concatenate([f.to_ndarray().ravel() for f in frames])[:total]
    silent = np.ones(total, dtype=bool)
    correlations, errors, gains = [], [], []
    for start, end in spans:
        heard, wanted = signal[start:end], target[start:end]
        require(
            np.ptp(heard) > 0 and np.ptp(wanted) > 0,
            path.name + " missing ASR input",
        )
        gain = float(np.dot(heard, wanted) / np.dot(wanted, wanted))
        corr = float(np.corrcoef(heard, wanted)[0, 1])
        error = float(np.linalg.norm(heard - wanted) / np.linalg.norm(wanted))
        require(corr > MIN_CORRELATION, path.name + " wrong ASR input or start time")
        require(
            error < MAX_ERROR and abs(gain - 1) < MAX_GAIN_ERROR,
            path.name + " altered speech level or mix",
        )
        gains.append(gain)
        correlations.append(corr)
        errors.append(error)
        # Ignore AAC ringing close to the cut, including a cue at sample zero.
        silent[max(0, start - rate // 20) : end + rate // 20] = False
    peak = float(np.max(np.abs(signal[silent]), initial=0))
    require(peak < MAX_SILENCE, path.name + " unexpected sound outside speech")
    return {
        **speech(spec),
        "sample_rate": rate,
        "duration_ms": float(audio_end * 1000),
        "correlations": correlations,
        "relative_errors": errors,
        "gains": gains,
        "silence_peak": peak,
    }
