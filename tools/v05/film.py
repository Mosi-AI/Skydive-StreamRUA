"""Conform a research film to real camera rolls and consumed voice samples.

The edit list lives with the deliverables. The movie never calls a model,
advances a simulator, changes playback speed or invents a contact sound.
"""

from __future__ import annotations

import json
import math
import re
import subprocess
from bisect import bisect_right
from contextlib import ExitStack
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw

from streamrua.bench.recorder import hashfile, save
from streamrua.v05.audit import demand, load, rows
from streamrua.v05.release.media import check_video

from .display import H, W, font, logo
from .edition import (
    AUDIO,
    FPS,
    SPF,
    Reader,
    export_video,
    stem,
    subtitles,
    tracks,
)
from .score_music import score

PAPER = (247, 246, 240)
GRAPHITE = (24, 29, 27)
INK = (14, 18, 21)
PLATFORMS = {"libero": "LIBERO", "twin": "RoboTwin", "dojo": "RoboDojo"}


def _identifier(value):
    demand(
        isinstance(value, str) and re.fullmatch(r"[a-zA-Z0-9_-]+", value),
        "Bad camera or take ID",
    )
    return value


class Roll:
    """The editorial clock must be identical on all cameras and the original audio."""

    def __init__(self, name, library, masters, records, stack):
        self.name = _identifier(name)
        folder = library / "demos" / name
        self.data = d = load(folder / "edition.json")
        self.code = _identifier(d["case"])
        self.platform = PLATFORMS[d["platform"]]
        self.recording = records / self.code / f"attempt-{d['attempt']:03d}"
        report = library / "reports" / f"{name}.json"
        self.report = load(report)
        demand(
            d["fps"] == FPS
            and name == f"{self.code}-{d['attempt']:03d}"
            and d["case"] == self.report["case"]
            and d["attempt"] == self.report["attempt"]
            and d["platform"] == self.report["platform"]
            and d["scored_success"] is self.report["success"]
            and d["audio_hz"] == AUDIO
            and d["receipt"]
            == self.report["receipt"]
            == hashfile(self.recording / "receipts.json")
            and d["report_sha256"] == hashfile(report)
            and d["movie"]["sha256"] == hashfile(folder / f"{self.code}.mp4"),
            "Wrong episode, report or version of the full edit",
        )
        self.frames = len(d["samples"])
        self.events = rows(self.recording / "events.jsonl")
        self.audio, self.cues, clips, _ = tracks(
            self.recording,
            self.events,
            self.frames,
            d["origin_ns"],
            d["recipe"]["translations"],
        )
        demand(
            self.cues == d["cue_sheet"] and clips == d["clips"], "Dialogue edit changed"
        )
        self.stack, self.masters = stack, masters / name
        self.readers = {}
        self.fingerprint = {
            "receipt": d["receipt"],
            "score": hashfile(report),
            "episode": hashfile(folder / "edition.json"),
            "cameras": {},
        }

    def camera(self, view):
        if view not in self.readers:
            path = self.masters / (_identifier(view) + ".mov")
            first = next(iter(self.readers.values()), None)
            reader = Reader(
                path, self.stack, self.data["receipt"], first.index if first else None
            )
            demand(
                reader.index["view"] == view
                and all(
                    reader.index[k] == self.data[k]
                    for k in (
                        "origin_ns",
                        "end_ns",
                        "samples",
                        "source_ns",
                        "last_physics_ns",
                    )
                ),
                "Camera offset, dropped frame or different solver trace",
            )
            self.fingerprint["cameras"][view] = reader.index["sha256"]
            self.readers[view] = reader
        return self.readers[view]


def _reel(rolls, shot, length):
    roll = rolls[shot["take"]]
    at = shot["at"]
    demand(
        type(at) is int and 0 <= at <= roll.frames - length,
        "Edit outside the recording",
    )
    cuts = shot["cuts"]
    points = [i for i, _ in cuts]
    demand(
        points
        and points[0] == 0
        and points == sorted(set(points))
        and all(type(i) is int and 0 <= i < length for i in points),
        "Invalid shot boundaries",
    )
    cameras = [roll.camera(view) for _, view in cuts]
    return lambda frame: cameras[bisect_right(points, frame) - 1].get(at + frame)


def _excerpt(roll, at, n, offset, stems):
    """Place a continuous source interval on the timeline. Never split words."""
    a, b, dest = at * SPF, (at + n) * SPF, offset * SPF
    cues = []
    for c in roll.cues:
        if c["end"] <= a or c["start"] >= b:
            continue
        demand(
            a <= c["start"] < c["end"] <= b,
            f"Split utterance in {roll.name} at frame {at}",
        )
        cues.append(
            {
                **c,
                "take": roll.name,
                "start": dest + c["start"] - a,
                "end": dest + c["end"] - a,
            }
        )
    for channel, tape in stems.items():
        tape[dest : dest + b - a] = roll.audio[channel][a:b]
    return cues


def _mix(stems, cues, music):
    """Use the same gain on both voices. Only the score ducks around speech."""
    dialogue = sum(stems.values())
    peak = max(float(np.max(np.abs(dialogue))), 0.001)
    gain = min(1.1, 0.83 / peak)
    level = np.ones(len(music), np.float32)
    for cue in cues:
        a, b = cue["start"], cue["end"]
        rise, fall = min(a, AUDIO // 3), min(len(level) - b, AUDIO // 2)
        part = level[a - rise : b + fall]
        np.minimum(
            part,
            np.interp(
                np.arange(a - rise, b + fall),
                [a - rise, a, b, b + fall],
                [1, 0.20, 0.20, 1],
            ),
            out=part,
        )
    backing = music * level[:, None] * 0.72
    mix = backing + gain * dialogue[:, None]
    scale = min(1.0, 0.89 / max(float(np.max(np.abs(mix))), 0.001))
    return mix * scale, backing * scale, gain * scale


def _clock(frame):
    seconds = frame // FPS
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def _ramp(frame, start, end):
    t = min(1.0, max(0.0, (frame - start) / (end - start)))
    return t * t * (3 - 2 * t)


@lru_cache(maxsize=10)
def _shade(size, radius, vertical):
    w, h = size
    t = np.linspace(0, 1, h if vertical else w)
    weight = (np.maximum(0.0, 1 - t / radius) ** 1.6 * 255).astype(np.uint8)
    return Image.fromarray(weight.reshape((-1, 1) if vertical else (1, -1))).resize(
        (w, h)
    )


def _fade_edge(im, side, radius, alpha):
    mask = _shade(im.size, radius, side in ("top", "bottom"))
    if side in ("right", "bottom"):
        mask = mask.transpose(
            Image.Transpose.FLIP_LEFT_RIGHT
            if side == "right"
            else Image.Transpose.FLIP_TOP_BOTTOM
        )
    im.paste(INK, (0, 0, *im.size), mask=mask.point(lambda v: round(v * alpha)))


def _write(im, xy, value, size, *, weight=500, color=PAPER, anchor="ls", width=None):
    face = font(size, weight)
    if width and face.getlength(value) > width:
        face = font(math.floor(size * width / face.getlength(value)), weight)
        demand(
            face.size >= 24 and face.getlength(value) <= width + 5,
            "Tight type in edit list",
        )
    ImageDraw.Draw(im).text(xy, value, font=face, anchor=anchor, fill=color)


def _chapter(image, layout, local):
    start, stop = layout["in"], layout["out"]
    opacity = _ramp(local, start, start + 13) * (1 - _ramp(local, stop - 12, stop))
    if opacity <= 0:
        return image
    graphic = image.copy()
    side = layout.get("side", "left")
    _fade_edge(graphic, side, 0.58, 0.76)
    x = 98 if side == "left" else W - 98
    anchor = "ls" if side == "left" else "rs"
    y = layout.get("baseline", 718) + round(14 * (1 - _ramp(local, start, start + 22)))
    _write(
        graphic,
        (x, y),
        layout["headline"],
        layout.get("size", 64),
        weight=490,
        anchor=anchor,
        width=840,
    )
    if layout.get("detail"):
        _write(
            graphic,
            (x, y + 55),
            layout["detail"],
            32,
            weight=440,
            anchor=anchor,
            width=810,
        )
    return graphic if opacity == 1 else Image.blend(image, graphic, opacity)


def _dialogue(image, active):
    if not active:
        return
    _fade_edge(image, "bottom", 0.40, 0.77)
    for j, cue in enumerate(reversed(active)):
        y = H - 78 - j * 68
        label = "Robot" if cue["channel"] == "robot" else "User"
        _write(
            image,
            (W / 2, y),
            f"{label}   /   {cue['en']}",
            44,
            weight=560,
            width=1640,
            anchor="ms",
        )


def _single(frame, shot, roll, original):
    # Camera-only cuts are continuous. A visible source clock identifies jumps.
    image = original.copy()
    _fade_edge(image, "top", 0.23, 0.46)
    marker = (
        f"{roll.platform}    /    {roll.code.upper()}     +{_clock(shot['at'] + frame)}"
    )
    stamp = roll.data["origin_ns"] + (shot["at"] + frame) * 10**9 // FPS
    if stamp > roll.data["last_physics_ns"]:
        marker += "    /    Final frame held for recorded speech"
    _write(image, (76, 75), marker, 26, weight=540)
    if "skip" in shot and frame < 51:
        elapsed = shot["skip"] / FPS
        _write(image, (76, 114), f"{elapsed:.1f} s omitted", 24, weight=460)
    if not roll.report["success"]:
        _write(image, (W - 76, 75), "Incomplete trial", 27, anchor="rs")
    for note in shot.get("notes", []):
        image = _chapter(image, note, frame)
    return image


def _mosaic(frame, shots, readers, rolls):
    wall = Image.new("RGB", (W, H), PAPER)
    _write(wall, (62, 108), "Independent recordings", 56, color=GRAPHITE)
    _write(
        wall, (W - 62, 104), "Wall clock    /    1×", 28, color=GRAPHITE, anchor="rs"
    )
    for i, shot in enumerate(shots):
        roll = rolls[shot["take"]]
        x, y = 62 + (i % 3) * 604, 164 + (i // 3) * 427
        tile = readers[i](frame).resize((588, 331), Image.Resampling.LANCZOS)
        wall.paste(tile, (x, y))
        _write(
            wall,
            (x, y + 369),
            f"{roll.platform}    /    {roll.code.upper()}",
            25,
            color=GRAPHITE,
        )
        stamp = ("+" if roll.report["success"] else "Incomplete   +") + _clock(
            shot["at"] + frame
        )
        _write(wall, (x + 588, y + 369), stamp, 24, color=GRAPHITE, anchor="rs")
    return wall


def _endcard(i, plan):
    card = Image.new("RGB", (W, H), PAPER)
    letters = plan["credit"]
    x = (W - font(98, 530).getlength(letters) - 137) / 2
    draw = ImageDraw.Draw(card)
    logo(draw, x, H // 2 - 52, 2.15, color=GRAPHITE)
    _write(card, (x + 137, H // 2 + 14), letters, 98, weight=530, color=GRAPHITE)
    _write(
        card,
        (W / 2, H // 2 + 105),
        plan["footer"],
        34,
        weight=430,
        color=GRAPHITE,
        anchor="ms",
    )
    return Image.blend(Image.new("RGB", card.size, PAPER), card, _ramp(i, 0, 15))


def _timeline(plan, rolls):
    cues, ranges, anchors = [], [], set()
    count = sum(shot["n"] for shot in plan["reels"])
    demand(90 * FPS <= count <= 120 * FPS, "Feature duration must be 90–120 seconds")
    stems = {
        k: np.zeros(count * SPF, dtype=np.float32)
        for k in ("user", "robot", "environment")
    }
    start = 0
    previous = None
    for shot in plan["reels"]:
        n = shot["n"]
        demand(type(n) is int and n > 0, "Empty shot")
        anchors.add(start)
        tiles = shot.get("grid")
        if tiles:
            demand(
                len(tiles) == 6 and len({row["take"] for row in tiles}) == 6,
                "Grid requires six independent recordings",
            )
            readers = [_reel(rolls, row, n) for row in tiles]
        elif shot.get("end"):
            demand(start + n == count and n >= 30, "End card must close the programme")
            readers = []
        else:
            roll = rolls[shot["take"]]
            demand("skip" not in shot, "Omitted time comes from source clocks")
            if previous and previous.get("take") == shot["take"]:
                gap = shot["at"] - previous["at"] - previous["n"]
                demand(gap >= 0, "Excerpts cannot reverse or repeat action")
                if gap:
                    # Keep these calculated marks off the supplied recipe.
                    shot = dict(shot, skip=gap)
            readers = [_reel(rolls, shot, n)]
            cues.extend(_excerpt(roll, shot["at"], n, start, stems))
            anchors.update(start + i for i, _ in shot["cuts"])
            for note in shot.get("notes", []):
                demand(0 <= note["in"] < note["out"] <= n, "Chapter exceeds its shot")
                anchors.add(start + (note["in"] + note["out"]) // 2)
                if "event" in note:
                    # Machine-event annotations cannot precede their source.
                    stamp = (
                        roll.data["origin_ns"]
                        + (shot["at"] + note["in"]) * 10**9 // FPS
                    )
                    row = note.get("row")
                    demand(
                        type(row) is int and 0 < row <= len(roll.events),
                        "An event annotation needs its exact log row",
                    )
                    event = roll.events[row - 1]
                    demand(
                        event["event"] == note["event"] and event["ns"] <= stamp,
                        "Annotation predates or misidentifies its evidence",
                    )
        ranges.append((start, shot, readers))
        previous = shot
        start += n
    return ranges, stems, cues, sorted(anchors)


def pictures(ranges, rolls, plan, cues, output):
    for offset, shot, readers in ranges:
        n = shot["n"]
        for i in range(n):
            if "grid" in shot:
                frame = _mosaic(i, shot["grid"], readers, rolls)
            elif shot.get("end"):
                frame = _endcard(i, plan)
            else:
                frame = _single(i, shot, rolls[shot["take"]], readers[0](i))
                active = [
                    c for c in cues if c["start"] <= (offset + i) * SPF < c["end"]
                ]
                _dialogue(frame, active)
                if shot.get("fade"):
                    fade = _ramp(i, n - shot["fade"], n - 1)
                    if fade:
                        frame = Image.blend(
                            frame, Image.new("RGB", frame.size, PAPER), fade
                        )
            if offset + i == plan["poster"]:
                frame.save(output / "poster.jpg", quality=96, subsampling=0)
            yield frame


def _silent(source, target, frames):
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-n",
            "-i",
            str(source),
            "-an",
            "-c:v",
            "copy",
            "-movflags",
            "+faststart",
            str(target),
        ],
        check=True,
    )
    streams = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "stream=codec_type",
                "-of",
                "json",
                str(target),
            ]
        )
    )
    demand(streams["streams"] == [{"codec_type": "video"}], "Expected a silent copy")
    check_video(target, frames, intra=False)
    return hashfile(target)


def assemble(recipe, library, masters, records, output):
    """Verify a receipt per episode, then conform, mix, title, mux and verify."""
    from streamrua.v05.release.score import admission

    plan = load(recipe)
    with ExitStack() as stack:
        rolls = {
            tag: Roll(tag, library, masters, records, stack) for tag in plan["takes"]
        }
        demand(
            len(rolls) == 6 and len({v.code for v in rolls.values()}) == 6,
            "The release requires six distinct tasks",
        )
        for roll in rolls.values():
            admission(roll.code, roll.recording)
        ranges, stems, cues, anchors = _timeline(plan, rolls)
        duration = len(stems["user"]) / AUDIO
        demand(duration == 108, "This original music edit is timed for 108 seconds")
        music = score(duration)
        demand(music.shape == (len(stems["user"]), 2), "Music duration mismatch")
        mix, backing, voice_gain = _mix(stems, cues, music)
        output.mkdir(parents=True, exist_ok=False)
        for name, array in stems.items():
            stem(output / (name + ".wav"), array)
        stem(output / "music.wav", music)
        stem(output / "music-mixed.wav", backing)
        stem(output / "mix.wav", mix)
        subtitles(output, cues)
        movie = output / "still-holding.mp4"
        frames = pictures(ranges, rolls, plan, cues, output)
        stats = export_video(movie, frames, mix, anchors=anchors, crf=15)
        silent = _silent(movie, output / "still-holding-silent.mp4", stats["frames"])
        demand((output / "poster.jpg").exists(), "Poster outside the conform")
        save(
            output / "film.json",
            {
                "recipe": plan,
                "fps": FPS,
                "audio_hz": AUDIO,
                "reel_start_frames": [r[0] for r in ranges],
                "sources": {k: roll.fingerprint for k, roll in rolls.items()},
                "audio": "Original score with synchronized user and robot speech. Grid carries music only.",
                "dialogue_gain": voice_gain,
                "cue_sheet": cues,
                "stems": {f.name: hashfile(f) for f in sorted(output.glob("*.wav"))},
                "film": stats,
                "silent_sha256": silent,
            },
        )
    print("Feature, silent edition and source map verified", output, flush=True)
