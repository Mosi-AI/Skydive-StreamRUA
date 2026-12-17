"""Compose a single original-speed film from the recorded host, audio and solver clocks."""

from __future__ import annotations

import argparse
import math
import json
import hashlib
from bisect import bisect_right
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw

from streamrua.bench.recorder import hashfile, save
from streamrua.v05.audit import demand, load, rows, verify_files
from streamrua.v05.libero.breakfast.timing import tracks
from ..display import fade, logo, text, stamp, MINT, LILAC, AMBER, WHITE, FPS
from ..encode import AUDIO, mux, scan, sound

CONFIG = Path(__file__).with_name("breakfast.json")
LABELS = ("Voice", "Model", "Motion")
COLORS = (MINT, (185, 171, 255), AMBER)
LEFT, RIGHT = 250, 1843
LEVELS = (913, 964, 1015)
SPAN = 16


def active(spans, t):
    return any(a <= t < b for a, b in spans)


def clean(s):
    return "".join(c for c in s if c.isalnum())


class Movie:
    def __init__(self, path, frames, report, *, review=False):
        self.path, self.folder = path, frames
        verify_files(path)
        self.report = load(report)
        demand(
            self.report["success"]
            and self.report["source"] == hashfile(path / "receipts.json"),
            "Run needs its own successful audit",
        )
        ev = rows(path / "events.jsonl")
        st = rows(path / "states.jsonl")
        self.trace = t = tracks(path, ev, st)
        self.audio = t["audio"]
        self.length = t["length"]
        self.total = math.ceil(self.length * FPS) + 1
        self.times = [(r["end"] - t["origin_ns"]) / 1e9 for r in st]
        self.times[0] = 0.0
        self._streams(ev, t)
        self.packets = [
            [
                r["step"],
                self.times[i],
                r["state"]["eef"],
                r["state"]["opening_mm"],
                r["state"]["joints"],
                r["seq"],
                r["index"],
                r["hold"],
            ]
            for i, r in enumerate(st)
        ]
        for (label, _, _), voice in zip(
            load(CONFIG)["libero"], self.audio, strict=True
        ):
            demand(
                clean(label) == clean(voice["text"]),
                "Caption differs from recognized speech",
            )
            voice["caption"] = label
        if not review:
            index = load(frames / "exposures.json")
            demand(
                index["source_sha256"] == self.report["source"]
                and index["origin_ns"] == t["origin_ns"]
                and index["frame_count"] == len(st) == len(index["frames"]),
                "Film provenance",
            )
            for r, (i, stamp_ns, name, digest) in zip(st, index["frames"]):
                demand(
                    r["step"] == i
                    and stamp_ns == r["end"]
                    and name == f"{i:06d}.png"
                    and digest == hashfile(frames / name),
                    "Invalid camera sample",
                )
        self._waveform(t)

    def _streams(self, ev, t, *, prefill=False):
        path = self.path
        self.decisions = [
            dict(
                seq=e["seq"],
                v=e["version"],
                at=(e["ns"] - t["origin_ns"]) / 1e9,
                mode=e["mode"],
            )
            for e in ev
            if e["event"] == "decision"
        ]
        self.models = []
        for e in ev:
            if e["event"] != "dispatch" or (not prefill and not e["version"]):
                continue
            folder = path / "queries" / f"{e['seq']:04d}"
            q = load(folder / "input.json")
            chunks = [
                p for p in ev if p.get("seq") == e["seq"] and p["event"] == "worker"
            ]
            began = next((p["received"] for p in chunks if p["kind"] == "begin"), None)
            if began is None:
                continue
            self.models.append(
                dict(
                    seq=e["seq"],
                    v=e["version"],
                    kind=e["kind"],
                    step=q["step"],
                    image_step=q["image_step"],
                    rgb=q["rgb"],
                    first_rgb=q["first_rgb"],
                    wire_image=q["wire_image"],
                    prompt=q["prompt"],
                    raw=(folder / "raw.txt").read_text(),
                    start=(began - t["origin_ns"]) / 1e9,
                    end=(chunks[-1]["received"] - t["origin_ns"]) / 1e9,
                    cancelled=bool(chunks[-1].get("cancelled")),
                    deltas=[
                        [(p["received"] - t["origin_ns"]) / 1e9, p["text"]]
                        for p in chunks
                        if p["kind"] == "delta"
                    ],
                )
            )
    def _waveform(self, t):
        self.track = sound(self)
        self.ranges = [t["voice"], t["model"], t["motion"]]
        self.wave = []
        for i in range(0, len(self.track), AUDIO // 30):
            segment = self.track[i : i + AUDIO // 30]
            rms = math.sqrt(float(segment @ segment) / len(segment))
            if rms > 0.0015:
                self.wave.append(
                    (
                        (i + len(segment)) / AUDIO,
                        max(1, round(17 * min(1, (rms * 8) ** 0.55))),
                    )
                )

    @lru_cache(maxsize=3)
    def frame(self, i):
        with Image.open(self.folder / f"{i:06d}.png") as f:
            im = f.convert("RGB")
        fade(im, top=181, bottom=380)
        d = ImageDraw.Draw(im)
        logo(d, 75, 53, 1.1)
        a = text(d, 148, 70, "Skydive", 39, weight=720)
        text(d, 158 + a, 70, "StreamRUA", 39, weight=520)
        text(d, 1522, 70, "LIBERO", 27, WHITE, weight=690)
        text(d, 1668, 70, "1×", 27, MINT)
        return im

    def timeline(self, d, t):
        t0 = max(0, t - SPAN)

        def x(s):
            return round(LEFT + (RIGHT - LEFT) * (s - t0) / SPAN)

        xnow = x(t)
        for tick in range(math.ceil(t0), math.floor(t0 + SPAN) + 1):
            if tick <= 0:
                continue
            anchor = x(tick)
            if tick % 4 == 0:
                d.line((anchor, 894, anchor, 1030), (47, 56, 63), 1)
            else:
                d.line((anchor, 1028, anchor, 1031), (81, 94, 104), 1)
        for row, (spans, label, color, y) in enumerate(
            zip(self.ranges, LABELS, COLORS, LEVELS)
        ):
            on = active(spans, t)
            lamp = color if on else (107, 119, 128)
            d.ellipse((77, y - 6, 89, y + 6), fill=lamp)
            text(d, 109, y, label, 29, color if on else (193, 201, 204), weight=620)
            d.line((LEFT, y, RIGHT, y), (77, 87, 94), width=2)
            for a, b in spans:
                if a > t or b < t0:
                    continue
                l, r = x(max(t0, a)), x(min(b, t))
                w = 2 if row == 0 else 5
                if r > l:
                    d.rounded_rectangle(
                        (l, y - w, r, y + w), radius=min(w, (r - l) // 2), fill=color
                    )
        for v, h in self.wave:
            if v > t:
                break
            if v >= t0:
                at = x(v)
                d.line((at, LEVELS[0] - h, at, LEVELS[0] + h), fill=MINT, width=2)
        d.line((xnow, 890, xnow, 1034), WHITE, width=2)
        d.polygon(((xnow - 5, 885), (xnow + 5, 885), (xnow, 891)), fill=WHITE)

    def paint(self, i):
        t = min(self.length, i / FPS)
        idx = bisect_right(self.times, t) - 1
        im = self.frame(idx).copy()
        d = ImageDraw.Draw(im)
        text(d, 1847, 70, stamp(t), 29, WHITE, right=True, family="code")
        voiced = next((e for e in reversed(self.audio) if e["start"] <= t), None)
        if voiced:
            n = voiced["v"]
            color = MINT if t < voiced["end"] else WHITE
            text(d, 76, 835, f"{n:02}", 31, MINT, family="code")
            d.line((141, 819, 141, 851), (148, 164, 174), 2)
            text(d, 169, 832, voiced["caption"], 43, color, family="han", width=908)
        cmd = next(
            (
                a
                for a in self.trace["actions"]
                if a["start"] <= t and a["end"] is not None and t < a["end"]
            ),
            None,
        )
        mode = next((e for e in reversed(self.decisions) if e["at"] <= t), None)
        if cmd:
            text(
                d,
                1846,
                835,
                cmd["raw"],
                28,
                (255, 213, 165),
                family="code",
                right=True,
                width=712,
            )
        elif mode and mode["mode"] == "HOLD":
            text(d, 1846, 835, "HOLD", 29, AMBER, family="code", right=True)
        elif active(self.trace["model"], t):
            text(d, 1846, 835, "GPT-6.3 Astra", 27, LILAC, weight=580, right=True)
        self.timeline(d, t)
        return im

    def render(self, target):
        target.mkdir(parents=True, exist_ok=False)
        path = target / "breakfast.mp4"
        meta = mux(
            path,
            (self.paint(i) for i in range(self.total)),
            self.track,
            crf=15,
            threads=8,
        )
        anchors = {0, self.total - 1}
        anchors.update(round((e["start"] + 0.52) * FPS) for e in self.audio)
        anchors.update(round(a["start"] * FPS) for a in self.trace["actions"])
        meta["validation"] = scan(
            path, self.track, self.total, anchors, reference=self.paint
        )
        meta["source"] = self.report["source"]
        meta["attempt"] = self.report["attempt"]
        meta["width"], meta["height"] = 1920, 1080
        meta["speed"] = 1
        save(target / "film.json", meta)
        save(target / "audit.json", self.report)
        self.export_trace(target)
        self.cover(target / "cover.webp")
        print(path, meta["bytes"], "bytes", meta["validation"]["pcm_correlation"])

    def export_trace(self, target):
        views = target / "views"
        views.mkdir()
        for q in self.models:
            for name, digest in (("image", q["rgb"]), ("first", q["first_rgb"])):
                if not digest or (views / f"{digest}.webp").exists():
                    continue
                origin = self.path / "queries" / f"{q['seq']:04d}" / f"{name}.png"
                with Image.open(origin) as view:
                    demand(
                        hashlib.sha256(view.convert("RGB").tobytes()).hexdigest()
                        == digest,
                        "Input view mismatch",
                    )
                    dest = views / f"{digest}.webp"
                    view.save(dest, format="WEBP", lossless=True, method=4)
                with Image.open(dest) as decoded:
                    demand(
                        hashlib.sha256(decoded.convert("RGB").tobytes()).hexdigest()
                        == digest,
                        "Published RGB differs from the model input",
                    )
        plain = dict(
            **self.trace,
            models=self.models,
            decisions=self.decisions,
            packets=self.packets,
        )
        (target / "trace.json").write_text(
            json.dumps(
                plain, ensure_ascii=False, separators=(",", ":"), allow_nan=False
            )
        )

    def cover(self, target):
        # Keep the playback clock at zero until play. Use one untouched
        # spectator frame for the thumbnail, without another time display.
        i = bisect_right(self.times, self.audio[2]["start"] + 1.7) - 1
        with Image.open(self.folder / f"{i:06d}.png") as frame:
            frame.save(target, format="WEBP", quality=94, method=5)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for option in ("source", "camera", "audit", "target"):
        p.add_argument(option, type=Path)
    p.add_argument("--review", type=int, nargs="+")
    args = p.parse_args()
    movie = Movie(args.source, args.camera, args.audit, review=bool(args.review))
    if args.review:
        args.target.mkdir(parents=True, exist_ok=False)
        for i in args.review:
            movie.paint(round(movie.times[i] * FPS) + 1).resize((1280, 720)).save(
                args.target / f"{i}.png"
            )
    else:
        movie.render(args.target)
