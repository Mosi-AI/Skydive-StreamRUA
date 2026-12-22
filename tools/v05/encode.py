"""Render a single original-speed take. The trailer can share the same muxer."""

from __future__ import annotations

import argparse
import hashlib
import math
import subprocess
import tempfile
import wave
from pathlib import Path

import av
import numpy as np
from scipy.signal import resample_poly

from streamrua.actions.speech import RATE, read_pcm
from streamrua.bench.recorder import hashfile
from streamrua.v05.audit import demand

from .display import FPS, H, Take, W
from .timeline import write

AUDIO = 48000
SPF = AUDIO // FPS


def sound(take):
    """Original ASR input aligned to the first packet epoch. No music or gating."""
    samples = np.zeros(take.total * SPF, dtype=np.float64)
    end = 0
    for e in take.audio:
        path = take.path / "audio" / f"{e['v']}.wav"
        demand(hashfile(path) == e["sha256"], "Wrong utterance")
        raw = np.frombuffer(read_pcm(path), "<i2").astype(float) / 32768
        data = resample_poly(raw, AUDIO, RATE)
        begin = round(e["start"] * AUDIO)
        demand(begin >= end, "Unordered or overlapping utterances")
        end = begin + len(data)
        demand(end <= len(samples), "Utterance exceeds the recorded clock")
        samples[begin:end] = data
    return samples


def mux(path, frames, audio, *, crf=16, threads=4, web_budget=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    demand(not path.exists(), "Choose a new movie path")
    count = len(audio) // SPF
    demand(count > 0 and audio.ndim in (1, 2), "Missing or invalid audio")
    channels = 1 if audio.ndim == 1 else audio.shape[1]
    demand(channels in (1, 2) and count * SPF == len(audio), "Unmatched audio timebase")
    demand(
        np.all(np.isfinite(audio)) and float(np.max(np.abs(audio))) < 0.999,
        "Audio clipping",
    )
    rate = 112 if channels == 1 else 192
    cap = math.floor(15.2 * 1024**2 * 8 * FPS / count / 1000) - rate if web_budget else None
    demand(cap is None or cap > 245, "Full length requires separate master and web budgets")
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "track.wav"
        with wave.open(str(wav), "wb") as out:
            out.setparams((channels, 2, AUDIO, 0, "NONE", "NONE"))
            out.writeframes(np.rint(audio * 32767).astype("<i2").tobytes())
        args = [
            "ffmpeg",
            "-nostdin",
            "-n",
            "-hide_banner",
            "-loglevel",
            "error",
            "-filter_threads",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{W}x{H}",
            "-r",
            str(FPS),
            "-i",
            "pipe:0",
            "-i",
            str(wav),
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-vf",
            "scale=out_color_matrix=bt709:out_range=tv:flags=lanczos+accurate_rnd,format=yuv420p",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-threads:v",
            str(threads),
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-crf",
            str(crf),
            *(["-maxrate", f"{cap}k", "-bufsize", f"{cap}k"] if cap else []),
            "-preset",
            "medium",
            "-g",
            str(2 * FPS),
            "-keyint_min",
            str(FPS // 2),
            "-c:a",
            "aac",
            "-b:a",
            f"{rate}k",
            "-movflags",
            "+faststart",
            "-metadata",
            "title=Skydive StreamRUA · v0.5",
            str(path),
        ]
        print("Mux", path.name, "frames", count, "cap", cap, "kbps", flush=True)
        with subprocess.Popen(args, stdin=subprocess.PIPE) as proc:
            written = 0
            for im in frames:
                demand(
                    im.size == (W, H) and im.mode == "RGB", "Unexpected composite size"
                )
                demand(written < count, "More display frames than audio")
                proc.stdin.write(im.tobytes())
                written += 1
                if written % 300 == 0:
                    print(written, "/", count, flush=True)
            proc.stdin.close()
            demand(proc.wait() == 0 and written == count, "Incomplete export")
    if web_budget:
        demand(path.stat().st_size < 16 * 1024**2, "Web asset too large")
    return {
        "frames": count,
        "fps": FPS,
        "duration": round(count / FPS, 6),
        "audio_hz": AUDIO,
        "channels": channels,
        "sha256": hashfile(path),
        "bytes": path.stat().st_size,
        "maxrate_kbps": cap,
        "crf": crf,
    }


def decoded_audio(path):
    with av.open(str(path)) as file:
        stream = file.streams.audio[0]
        demand(
            stream.rate == AUDIO and stream.codec.name == "aac", "Expected 48 kHz AAC"
        )
        pieces = []
        position = 0
        for frame in file.decode(stream):
            demand(round(frame.time * AUDIO) == position, "AAC discontinuity")
            samples = frame.to_ndarray()
            demand(samples.dtype == np.float32, "Expected float32 AAC")
            pieces.append(samples.mean(axis=0))
            position += frame.samples
    return np.concatenate(pieces)


def scan(path, expected, count, anchors, *, reference):
    """Decode every PTS, recover actual audio and compare the requested key frames."""
    audio = decoded_audio(path)
    if expected.ndim > 1:
        expected = expected.mean(axis=1)
    demand(
        len(expected) <= len(audio) < len(expected) + 1024,
        "Lost audio or unexpected padding",
    )
    audio = audio[: len(expected)]
    peak = float(np.max(np.abs(audio)))
    correlation = float(np.corrcoef(expected, audio)[0, 1])
    demand(peak < 1 and correlation > 0.985, "Audio mismatch or clipping")
    scores = []
    seen = 0
    with av.open(str(path)) as file:
        stream = file.streams.video[0]
        demand(
            stream.average_rate == FPS and (stream.width, stream.height) == (W, H),
            "Video format mismatch",
        )
        stream.codec_context.thread_count = 2
        for i, frame in enumerate(file.decode(stream)):
            demand(frame.pts * frame.time_base * FPS == i, "Frame discontinuity")
            seen += 1
            if i not in anchors:
                continue
            raw = np.asarray(reference(i).resize((480, 270)), dtype=np.float32)
            decoded = np.asarray(frame.to_image().resize((480, 270)), dtype=np.float32)
            err = float(np.mean((raw - decoded) ** 2))
            scores.append([i, round(10 * math.log10(255**2 / max(1e-9, err)), 3)])
    demand(seen == count and len(scores) == len(anchors), "Incomplete decode")
    demand(min(v for _, v in scores) > 28, "Key frame mismatch")
    return {
        "decoded_frames": seen,
        "decoded_peak": peak,
        "pcm_correlation": correlation,
        "psnr_db_480x270": scores,
    }


def render(take, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{take.scene}.mp4"
    soundtrack = sound(take)

    def time_at(i):
        return min(take.length, i / FPS)

    def paint(i):
        return take.paint(time_at(i))

    selected = [take.index(time_at(i)) for i in range(take.total)]
    demand(
        selected == sorted(selected) and selected[-1] == len(take.frames) - 1,
        "Exposure range",
    )
    anchors = {0, take.total - 1}
    for a in take.actions:
        anchors.add(round((a["first"] + a["end"]) * FPS / 2))
    for e in take.audio:
        anchors.add(round((e["end"] + e["onset"]) * FPS / 2))
    result = mux(path, (paint(i) for i in range(take.total)), soundtrack)
    result.update(
        source=take.trace["source"],
        scene=take.scene,
        origin="first audio packet",
        captions="ASR partials, final text, verified punctuation, English translation",
        frame_map_sha256=hashlib.sha256(
            np.asarray(selected, "<u4").tobytes()
        ).hexdigest(),
        distinct_exposures=len(set(selected)),
        available_exposures=len(take.frames),
    )
    result.update(scan(path, soundtrack, take.total, anchors, reference=paint))
    decoded = decoded_audio(path)
    receipts = []
    for v in take.audio:
        i, j = round(v["start"] * AUDIO), round(v["end"] * AUDIO)
        corr = float(np.corrcoef(soundtrack[i:j], decoded[i:j])[0, 1])
        demand(corr > 0.985, "Utterance mismatch")
        receipts.append(
            {"v": v["v"], "correlation": corr, "start_sample": i, "end_sample": j}
        )
    result["utterances"] = receipts
    write(path.with_suffix(".json"), result)
    print(result, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("recording", "frames", "data", "out"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    demand(
        not a.out.resolve().is_relative_to(a.recording.resolve()),
        "Preserve sealed recordings",
    )
    render(Take(a.recording, a.frames, a.data), a.out)
