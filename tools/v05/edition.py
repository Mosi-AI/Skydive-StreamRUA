"""A real-time multicamera edit from a single receipt, with sample-aligned stems."""

from __future__ import annotations

import html
import subprocess
import wave
from bisect import bisect_right
from contextlib import ExitStack

import av
import numpy as np
from PIL import Image
from scipy.signal import resample_poly

from streamrua.actions.speech import read_pcm
from streamrua.bench.recorder import hashfile, save
from streamrua.v05.audit import demand, load, rows
from streamrua.v05.release.media import FPS, SECOND, check_video
from streamrua.v05.release.score import _voices, admission

from .encode import AUDIO, SPF, mux, scan


def stem(path, data):
    """Uncompressed 48 kHz PCM. No compression, retiming or dialogue replacement."""
    channels = 1 if data.ndim == 1 else data.shape[1]
    demand(channels in (1, 2) and np.isfinite(data).all(), "Invalid PCM")
    demand(np.max(np.abs(data)) < 1, "Stem clipping")
    with path.open("xb") as f, wave.open(f, "wb") as out:
        out.setparams((channels, 2, AUDIO, 0, "NONE", "NONE"))
        out.writeframes(np.rint(data * 32767).astype("<i2").tobytes())


def _timecode(samples, sep):
    t = round(samples * 1000 / AUDIO)
    s, ms = divmod(t, 1000)
    m, sec = divmod(s, 60)
    h, minute = divmod(m, 60)
    return f"{h:02}:{minute:02}:{sec:02}{sep}{ms:03}"


def subtitles(folder, cues):
    for language in ("zh", "en"):
        for suffix, sep in (("vtt", "."), ("srt", ",")):
            lines = ["WEBVTT", ""] if suffix == "vtt" else []
            for i, cue in enumerate(cues, 1):
                role = cue["channel"]
                if language == "zh":
                    role = {"user": "用户", "robot": "机器人"}[role]
                else:
                    role = role.capitalize()
                start, end = (_timecode(cue[k], sep) for k in ("start", "end"))
                text = html.escape(cue[language], quote=False)
                lines.extend([str(i), f"{start} --> {end}", f"{role} · {text}", ""])
            with (folder / f"{language}.{suffix}").open("x") as out:
                out.write("\n".join(lines) + "\n")


def tracks(root, events, frames, origin, translations):
    """Only consumed sample intervals make it to tape. Never replay cancelled suffixes."""
    audio = {
        k: np.zeros(frames * SPF, np.float32) for k in ("user", "robot", "environment")
    }
    captions, cues, clips = {}, [], []
    settings = load(root / "ticket.json")["settings"]["inputs"]

    def add(channel, number, path, segments, transcript, complete):
        pcm = read_pcm(path)
        offset = 0
        voiced = []
        for start, end, n in segments:
            part = pcm[2 * offset : 2 * (offset + n)]
            offset += n
            a = round((start - origin) * AUDIO / SECOND)
            b = a + 3 * n
            demand(0 <= a < b <= frames * SPF, "PCM segment outside movie")
            voiced.extend(_voices(part, start))
            data = np.frombuffer(part, "<i2").astype(np.float32) / 32768
            audio[channel][a:b] += resample_poly(data, 3, 1)
            clips.append(
                {
                    "channel": channel,
                    "id": number,
                    "sample": a,
                    "length": b - a,
                    "source_offset_16k": offset - n,
                    "path": str(path.relative_to(root)),
                    "source_start_ns": start,
                    "source_end_ns": end,
                }
            )
        demand(len(pcm) == offset * 2, "Unaccounted audio samples")
        if not voiced:
            return
        key = f"{channel}-{number}"
        entry = translations.get(key)
        if complete:
            phrase = transcript
            translation = entry
        else:
            # A partial clause needs a human transcript of the heard prefix.
            # An unintelligible transient can be documented without captioning.
            demand(isinstance(entry, dict), f"Review actual audio prefix in {key}")
            if entry.get("inaudible"):
                return
            phrase, translation = entry["zh"], entry["en"]
            demand(
                transcript.startswith(phrase.rstrip("…")),
                "Caption exceeds audible candidate",
            )
        demand(
            phrase and isinstance(translation, str) and translation,
            f"Missing translation for {key}",
        )
        cues.append(
            {
                "channel": channel,
                "id": number,
                "start": round((voiced[0][0] - origin) * AUDIO / SECOND),
                "end": round((voiced[-1][1] - origin) * AUDIO / SECOND),
                "zh": phrase,
                "en": translation,
            }
        )

    for event in events:
        if event["event"] == "speech":
            number = event["turn_id"]
            metadata = load(root / f"audio/{number}.json")
            first = metadata["start_ns"]
            n = metadata["samples"]
            add(
                "user",
                number,
                root / f"audio/{number}.wav",
                [(first, first + n * 62500, n)],
                settings["turns"][number - 1]["text"],
                True,
            )
        elif event["event"] == "caption":
            captions[event["reply_id"]] = event["text"]
        elif event["event"] == "playback" and event["samples"]:
            number = event["reply_id"]
            add(
                "robot",
                number,
                root / f"answers/{number}.wav",
                event["intervals"],
                captions[number],
                not (event["cancelled"] or event["error"]),
            )
    # Global, fixed gain, chosen once per programme (including any overlap).
    mix = sum(audio.values())
    gain = min(1.0, 0.82 / max(float(np.abs(a).max()) for a in (*audio.values(), mix)))
    for data in audio.values():
        data *= gain
    return audio, sorted(cues, key=lambda c: c["start"]), clips, gain


class Reader:
    """Seek only among validated, all-intra, wall-clock masters of the same take."""

    def __init__(self, path, stack, receipt, expected=None):
        index = load(path.with_suffix(".index.json"))
        demand(
            index["receipt"] == receipt and index["sha256"] == hashfile(path),
            "Wrong camera file",
        )
        demand(index["fps"] == FPS, "Camera rate mismatch")
        if expected:
            for k in (
                "origin_ns",
                "end_ns",
                "source_ns",
                "samples",
                "state_clock_sha256",
            ):
                demand(index[k] == expected[k], "Camera clocks or recordings differ")
        self.index = index
        self.file = stack.enter_context(av.open(str(path)))
        self.stream = self.file.streams.video[0]
        self.stream.codec_context.thread_count = 2
        self.next = self.iterator = None

    def get(self, i):
        demand(0 <= i < len(self.index["samples"]), "Shot out of range")
        if i != self.next:
            self.file.seek(round(i / FPS / self.stream.time_base), stream=self.stream)
            self.iterator = self.file.decode(self.stream)
        frame = next(self.iterator)
        demand(frame.pts * frame.time_base * FPS == i, "Master seek mismatch")
        self.next = i + 1
        return Image.fromarray(
            frame.to_ndarray(format="rgb24", src_colorspace="ITU709")
        )


def export_video(path, frames, audio, *, anchors=(), crf=16):
    """Decode every delivered frame, recover the output PCM and verify key images."""
    count = len(audio) // SPF
    check = {0, count - 1, count // 2, *anchors}
    stored = {}

    def capture():
        for index, image in enumerate(frames):
            if index in check:
                stored[index] = image.resize((480, 270))
            yield image

    result = mux(path, capture(), audio, crf=crf, threads=6, web_budget=False)
    result["format"] = check_video(path, count, intra=False)
    result["audit"] = scan(
        path, audio, count, sorted(check), reference=stored.__getitem__
    )
    return result


def timeline(events, origin):
    """Preserve log order and clocks, including audio timestamps before logging.

    A final event records a semantic decision at ns. Its earlier final_ns is
    the ASR result. The occurrence clocks are not new control steps.
    """
    out = []
    for index, event in enumerate(events):
        stamp = event["ns"]
        item = {
            k: event[k]
            for k in (
                "event",
                "step",
                "version",
                "seq",
                "index",
                "turn_id",
                "reply_id",
                "window_id",
                "incident_id",
                "provider",
                "kind",
                "reason",
                "ns",
                "start_ns",
                "onset_ns",
                "final_ns",
                "first_ns",
                "intent",
                "mode",
                "label",
                "choice",
                "applied",
                "drop",
                "verdict",
                "authority",
                "trigger",
                "exposures",
            )
            if k in event
        }
        item["source_row"] = index + 1
        item["seconds"] = (stamp - origin) / SECOND
        item["frame_at_or_after"] = ((stamp - origin) * FPS + SECOND - 1) // SECOND
        out.append(item)
    return out


def publish(case, root, plan, masters, output, report):
    """Full-length edit. Every cut changes only the camera, never the source time."""
    ticket, _ = admission(case, root)
    receipt = hashfile(root / "receipts.json")
    checks = load(report)
    demand(
        checks["receipt"] == receipt and checks["case"] == case,
        "Score is not from this take",
    )
    recipe = load(plan)
    cuts = recipe["cuts"]
    starts = [k for k, _ in cuts]
    demand(
        starts
        and starts[0] == 0
        and starts == sorted(set(starts))
        and all(type(k) is int for k in starts),
        "Invalid frame edits",
    )
    output.mkdir(parents=True, exist_ok=False)
    with ExitStack() as stack:
        readers, first = {}, None
        for view in dict.fromkeys(v for _, v in cuts):
            reader = Reader(masters / f"{view}.mov", stack, receipt, first)
            demand(reader.index["view"] == view, "Mislabelled camera")
            readers[view] = reader
            if first is None:
                first = reader.index
        frames, origin = len(first["samples"]), first["origin_ns"]
        demand(starts[-1] < frames, "Invalid final edit")
        events = rows(root / "events.jsonl")
        audio, cues, clips, gain = tracks(
            root, events, frames, origin, recipe["translations"]
        )
        for channel, pcm in audio.items():
            stem(output / f"{channel}.wav", pcm)
        subtitles(output, cues)
        save(output / "timeline.json", timeline(events, origin))

        def edit():
            for i in range(frames):
                view = cuts[bisect_right(starts, i) - 1][1]
                frame = readers[view].get(i)
                if i == recipe["poster"]:
                    frame.save(output / "poster.jpg", quality=95, subsampling=0)
                yield frame

        mixed = np.repeat(sum(audio.values())[:, None], 2, axis=1)
        delivered = export_video(output / f"{case}.mp4", edit(), mixed, anchors=starts)
        demand((output / "poster.jpg").is_file(), "Poster frame missing")
        save(
            output / "edition.json",
            {
                "case": case,
                "receipt": receipt,
                "attempt": ticket["attempt"],
                "platform": ticket["scene"],
                "scored_success": checks["success"],
                "report_sha256": hashfile(report),
                "timeline_sha256": hashfile(output / "timeline.json"),
                "origin_ns": origin,
                "last_physics_ns": first["last_physics_ns"],
                "end_ns": first["end_ns"],
                "clock": "monotonic_ns",
                "fps": FPS,
                "samples": first["samples"],
                "source_ns": first["source_ns"],
                "audio_hz": AUDIO,
                "clips": clips,
                "environment": "silent, no sound source in simulator",
                "gain": gain,
                "cue_sheet": cues,
                "recipe": recipe,
                "cameras": {k: v.index["sha256"] for k, v in readers.items()},
                "movie": delivered,
            },
        )
    print("Full episode verified", output, flush=True)


def _audio_digest(path):
    # Cameras carry exactly the same AAC packets, including their original delay.
    return subprocess.check_output(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(path),
            "-map",
            "0:a:0",
            "-c:a",
            "copy",
            "-f",
            "hash",
            "-hash",
            "sha256",
            "-",
        ],
        text=True,
    ).strip()


def angles(episode, masters, output, start, length):
    """Browser-ready synchronized camera streams and a silent, contiguous preview."""
    data = load(episode / "edition.json")
    movie = episode / (data["case"] + ".mp4")
    frames = len(data["samples"])
    demand(
        movie.resolve().parent == episode.resolve()
        and hashfile(movie) == data["movie"]["sha256"]
        and frames == data["movie"]["frames"]
        and data["fps"] == FPS,
        "Unverified full edit",
    )
    demand(
        6 * FPS <= length <= 10 * FPS and 0 <= start <= frames - length,
        "Preview must span 6–10 uninterrupted seconds",
    )
    check = _audio_digest(movie)
    output.mkdir(parents=True, exist_ok=False)
    sources = {}
    for key in sorted(data["cameras"]):
        demand(key and key.isidentifier(), "Invalid camera ID")
        with ExitStack() as stack:
            reader = Reader(masters / f"{key}.mov", stack, data["receipt"])
            demand(
                reader.index["sha256"] == data["cameras"][key]
                and reader.index["view"] == key
                and all(
                    reader.index[k] == data[k]
                    for k in (
                        "origin_ns",
                        "end_ns",
                        "samples",
                        "source_ns",
                        "last_physics_ns",
                    )
                ),
                "Camera cuts must preserve the full episode clock",
            )
        sources[key] = masters / f"{key}.mov"
    encoded = {}
    for key, path in [("preview", movie), *sources.items()]:
        proxy = output / f"{key}.mp4"
        src = ["-i", str(path), "-map", "0:v:0"]
        filters = "format=yuv420p"
        count = frames
        if key == "preview":
            src.append("-an")
            filters = f"trim=start_frame={start}:end_frame={start + length},setpts=PTS-STARTPTS,{filters}"
            count = length
        else:
            src = [
                "-i",
                str(path),
                "-i",
                str(movie),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:a",
                "copy",
            ]
        subprocess.run(
            [
                "ffmpeg",
                "-n",
                "-nostdin",
                "-loglevel",
                "error",
                "-filter_threads",
                "1",
                *src,
                "-vf",
                filters,
                "-c:v",
                "libx264",
                "-crf",
                "17",
                "-preset",
                "veryfast",
                "-threads:v",
                "5",
                "-colorspace",
                "bt709",
                "-color_primaries",
                "bt709",
                "-color_trc",
                "bt709",
                "-color_range",
                "tv",
                "-g",
                str(FPS),
                "-movflags",
                "+faststart",
                str(proxy),
            ],
            check=True,
        )
        check_video(proxy, count, intra=False)
        if key != "preview":
            demand(_audio_digest(proxy) == check, "Camera change would alter sound")
        encoded[key] = hashfile(proxy)
        print(key, "verified", count, flush=True)
    save(
        output / "angles.json",
        {
            "edition": hashfile(episode / "edition.json"),
            "receipt": data["receipt"],
            "audio": check,
            "fps": FPS,
            "cameras": data["cameras"],
            "sha256": encoded,
            "preview": {"start": start, "frames": length, "audio": False},
        },
    )
