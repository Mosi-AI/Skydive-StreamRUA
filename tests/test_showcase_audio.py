"""Offline release checks with generated tones only. No real ASR or model."""

import json
import subprocess
import wave
from hashlib import sha256
from itertools import product

import imageio_ffmpeg
import numpy as np
import pytest

from tools import check_release, stream_film
from tools import showcase_audio as audio


def fixture(docs):
    data = docs / "data"
    (data / "voice-v03").mkdir(parents=True)
    (docs / "media").mkdir()
    pts = list(range(0, 1500, 50))
    cues = []
    signal = np.zeros(24000, dtype="<i2")
    for i, start in enumerate((0, 750)):
        t = np.arange(4000) / 16000
        raw = (
            10000
            * np.sin(2 * np.pi * (220 + 310 * i + 800 * t) * t)
            * np.hanning(len(t))
        ).astype("<i2")
        signal[start * 16 : start * 16 + len(raw)] = raw
        path = data / "voice-v03" / f"cue-{i}.wav"
        with wave.open(str(path), "wb") as out:
            out.setparams((1, 2, 16000, 0, "NONE", ""))
            out.writeframes(raw.tobytes())
        cues.append(
            {
                "path": path.relative_to(docs).as_posix(),
                "start_ms": start,
                "sha256": sha256(path.read_bytes()).hexdigest(),
            }
        )
    movies, bench = {}, {}
    for base in (*audio.CAMERAS, "camera-recall", *audio.SCENES):
        camera = base.startswith("camera-")
        digest = sha256(base.encode()).hexdigest()
        if not camera:
            bench[base] = {
                "source_camera_sha256": digest,
                "steps": 373,
                "edit": 6,
                "takeover": 48,
            }
        for lang in ("zh", "en"):
            name = (
                base + ("-en" if lang == "en" else "")
                if camera
                else f"bench-{base}-{lang}"
            )
            movies[name] = {
                "recording": base,
                "source_camera_sha256": digest,
                "mode": "host" if base.endswith("-real") else "guided",
                "pts_ms": pts,
                "duration_ms": 1500,
                "audio": cues,
            }
    (data / "bench-timing.json").write_text(json.dumps(bench))
    (data / "current-films.json").write_text(
        json.dumps({"schema": 1, "movies": movies})
    )
    return signal


def encode(docs, signal, rate=48000):
    path = docs / "media" / "mock.mp4"
    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-nostdin",
        "-loglevel",
        "error",
        "-n",
        "-f",
        "lavfi",
        "-i",
        "color=black:s=32x32:r=20:d=1.50",
        "-f",
        "s16le",
        "-ar",
        "16000",
        "-ac",
        "1",
        "-i",
        "pipe:0",
        "-c:v",
        "libx264",
        "-threads",
        "1",
        "-c:a",
        "aac",
        "-ar",
        str(rate),
        "-b:a",
        "96k",
        str(path),
    ]
    subprocess.run(cmd, input=signal.tobytes(), check=True)
    return path


@pytest.mark.parametrize("rate", [16000, 48000])
def test_two_cues_including_sample_zero_and_report_binding(tmp_path, rate):
    raw = fixture(tmp_path)
    movies = audio.current_films(tmp_path)
    path = encode(tmp_path, raw, rate)
    result = audio.inspect(path, movies["camera-stream"])
    assert result["sample_rate"] == rate
    assert result["duration_ms"] == 1500
    assert result["starts_ms"] == [0, 750]
    assert len(result["correlations"]) == 2
    digest = sha256(path.read_bytes()).hexdigest()
    manifest = {name + ".mp4": digest for name in movies}
    report = {
        name: {
            **audio.identity(spec, digest),
            "frames": 30,
            "duration_ms": 1500,
            "last_pts_ms": 1450,
            "size": [32, 32],
            "audio": result,
        }
        for name, spec in movies.items()
    }
    audio.check_report(movies, report, manifest)
    for key, value in (
        ("sha256", "a" * 64),
        ("pts_sha256", "b" * 64),
        ("size", [64, 32]),
        ("duration_ms", 1550),
        ("audio", None),
        ("audio", dict(result, starts_ms=[0, 751])),
        ("audio", dict(result, correlations=[1.0, 0.8])),
    ):
        with pytest.raises(ValueError):
            broken = {**report["camera-stream"], key: value}
            audio.check_report(movies, {**report, "camera-stream": broken}, manifest)


@pytest.mark.parametrize("fault", ["offset", "gain", "music", "other", "missing"])
def test_rejects_wrong_aac_even_with_correct_wav_hash(tmp_path, fault):
    signal = fixture(tmp_path)
    movie = audio.current_films(tmp_path)["camera-9b"]
    if fault == "offset":
        movie["audio"][1]["start_ms"] += 1
    elif fault == "gain":
        signal //= 2
    elif fault == "music":
        signal[6000:10000] = signal[:4000]
    elif fault == "other":
        signal[12000:16000] = signal[:4000]
    else:
        signal[12000:16000] = 0
    with pytest.raises(ValueError, match="ASR input|level|outside speech"):
        audio.inspect(encode(tmp_path, signal), movie)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("pts_ms", [0, 80, 80, 1450]),
        ("pts_ms", [0, 80, 251, 1450]),
        ("pts_ms", [False, 80, 250, 1450]),
        ("duration_ms", 1450),
        ("mode", "unknown"),
        ("recording", "changed"),
        ("source_camera_sha256", "f" * 64),
        ("audio", []),
    ],
)
def test_invalid_or_mismatched_language_metadata(tmp_path, field, value):
    fixture(tmp_path)
    path = tmp_path / "data/current-films.json"
    index = json.loads(path.read_text())
    index["movies"]["camera-recall-en"][field] = value
    path.write_text(json.dumps(index))
    with pytest.raises(ValueError):
        audio.current_films(tmp_path)


def test_film_clock_has_no_tick_count_or_hold_assumption(tmp_path):
    signal = fixture(tmp_path)
    doc = tmp_path / "data/current-films.json"
    index = json.loads(doc.read_text())
    for spec in index["movies"].values():
        del spec["duration_ms"]
    doc.write_text(json.dumps(index))
    film = audio.current_films(tmp_path)["bench-libero-en"]
    assert film["pts_ms"] == list(range(0, 1500, 50))
    path = encode(tmp_path, signal)
    assert audio.inspect(path, film)["duration_ms"] == 1500
    with pytest.raises(ValueError, match="film duration"):
        audio.inspect(path, {**film, "duration_ms": 1550})


def test_legacy_names_and_bench_source_are_independent(tmp_path):
    for real, lang in product((False, True), ("zh", "en")):
        stem = "legacy-camera-stream" + ("-real" if real else "")
        assert stream_film.name(real, lang) == stem + ("-en" if lang == "en" else "")
    fixture(tmp_path)
    path = tmp_path / "data/bench-timing.json"
    original = json.loads(path.read_text())
    for field, value in (
        ("takeover", 6),
        ("steps", 47),
        ("edit", True),
        ("source_camera_sha256", "0" * 64),
    ):
        changed = {**original["libero"], field: value}
        path.write_text(json.dumps({**original, "libero": changed}))
        with pytest.raises(ValueError, match="libero physics ticks"):
            audio.current_films(tmp_path)


def test_only_declared_asr_inputs_in_voice_folder(tmp_path, monkeypatch):
    fixture(tmp_path)
    for key, value in (
        ("ROOT", tmp_path),
        ("DOCS", tmp_path),
        ("DATA", tmp_path / "data"),
    ):
        monkeypatch.setattr(check_release, key, value)
    assert check_release.inspect_tree() == 4
    assert not check_release.reviewed_binary(tmp_path / "data/extra.wav")
    movie = audio.current_films(tmp_path)["bench-robotwin-zh"]
    for key, value in (
        ("path", "data/voice-v03/../other.wav"),
        ("path", "/x.wav"),
        ("path", "data/voice-v03/x.mp3"),
        ("sha256", "0" * 64),
    ):
        with pytest.raises(ValueError, match="ASR"):
            audio.pcm(tmp_path, {**movie["audio"][0], key: value})
