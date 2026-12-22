"""Draw a sparse instrument layer over a measured physical frame. No motion synthesis."""

from __future__ import annotations

import math
import os
from bisect import bisect_right
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from streamrua.bench.recorder import hashfile
from streamrua.v05.audit import demand, load
from streamrua.v05.ledger import BASE

from .exposures import FPS, SEC

W, H = 1920, 1080
INK = (8, 15, 19)
WHITE = (248, 250, 248)
GRAY = (197, 210, 214)
MINT = (116, 250, 201)
AMBER = (255, 184, 111)
LILAC = (180, 184, 255)
FONTS = BASE / "assets/fonts"
MONO = Path(
    os.getenv("V05_MONO", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf")
)

TITLES = {
    "libero": ("01", "LIBERO", "MuJoCo", "移动中抓取", "On the move"),
    "twin": ("02", "RoboTwin", "SAPIEN", "空中交接", "Hand to hand"),
    "dojo": ("03", "RoboDojo", "Isaac Sim", "放回，再继续", "Back where it was"),
}


@lru_cache(maxsize=80)
def font(size, weight=600, family="latin"):
    if family == "han":
        return ImageFont.truetype(str(FONTS / "SkydiveHan.ttf"), size)
    if family == "code":
        return ImageFont.truetype(str(MONO), size)
    f = ImageFont.truetype(str(FONTS / "DM-Sans.ttf"), size)
    f.set_variation_by_axes([36, weight])
    return f


def text(
    d,
    x,
    y,
    s,
    size,
    color=WHITE,
    *,
    weight=600,
    width=None,
    right=False,
    family="latin",
):
    face = font(size, weight, family)
    if width and (n := face.getlength(s)) > width:
        size = max(13, int(size * width / n))
        face = font(size, weight, family)
        demand(face.getlength(s) <= width + 4, "Label too long: " + s)
    d.text((x, y), s, font=face, fill=color, anchor="rm" if right else "lm")
    return round(face.getlength(s))


def logo(d, x, y, scale=1.0, color=MINT):
    for i, (a, b) in enumerate(((0, 47), (7, 40), (14, 33))):
        top = i * 11
        d.polygon(
            [
                (x + scale * u, y + scale * v)
                for u, v in ((a, top), (b, top), (b - 6, top + 7), (a + 6, top + 7))
            ],
            fill=color,
        )


def stamp(s):
    whole = int(max(0, s) * 10 + 1e-6)
    return f"{whole // 600:02}:{whole // 10 % 60:02}.{whole % 10}"


@lru_cache(maxsize=4)
def veil(height, darkness, top):
    # Full transparency outside the top and bottom caption areas.
    values = []
    for y in range(height):
        t = y / (height - 1)
        t = 1 - t if top else t
        u = t if top else 1 - (1 - t) ** 1.75
        values.append(round(darkness * u * u * (3 - 2 * u)))
    line = Image.new("L", (1, height))
    line.putdata(values)
    return line.resize((W, height))


def fade(im, *, top=185, bottom=332):
    im.paste(INK, (0, 0, W, top), veil(top, 204, True))
    im.paste(INK, (0, H - bottom, W, H), veil(bottom, 251, False))


def previous(rows, key, t):
    return next((e for e in reversed(rows) if e[key] <= t), None)


def waveform(d, voice, t, xy, color, count=23):
    x, y = xy
    position = math.floor((t - voice["start"]) * 50)
    for i in range(count):
        j = position + i + 1 - count
        v = voice["wave"][j] / 255 if 0 <= j < len(voice["wave"]) else 0
        r = 2 + round(17 * math.sqrt(v))
        d.rounded_rectangle(
            (x + i * 6, y - r, x + i * 6 + 3, y + r), radius=2, fill=color
        )


class Take:
    """Strict sample-and-hold using the preceding native, time-stamped image."""

    def __init__(self, source, camera, data):
        self.path = Path(source)
        self.camera = Path(camera)
        self.info = load(self.camera / "exposures.json")
        self.scene = self.info["scene"]
        self.title = TITLES[self.scene]
        self.trace = load(Path(data) / f"{self.scene}.json")
        self.paths = load(Path(data) / f"{self.scene}-path.json")
        demand(self.trace["source"] == self.paths["source"], "Mismatched projection")
        self.trail_ts = [p[0] for p in self.paths["measured"]]
        self.length = self.trace["duration"]
        self.zero = self.info["origin_ns"]
        demand(
            self.info["source_sha256"]
            == self.trace["source"]
            == hashfile(self.path / "receipts.json"),
            "Mismatched capture",
        )
        demand(
            abs((self.info["end_ns"] - self.zero) / SEC - self.length) < 1e-6,
            "Mismatched clocks",
        )
        self.frames = self.info["frames"]
        self.stamps = [r[1] for r in self.frames]
        self.root = self.path if self.info["source"] == "native" else self.camera
        self.last = None
        self.pixels = None
        self.audio = self.trace["speech"]
        self.actions = self.trace["actions"]
        self.jobs = self.trace["requests"]
        self.flow = self.scene == "libero" and any(
            q["kind"] == "anticipate" for q in self.jobs
        )
        self.foreground = (
            [q for q in self.jobs if q["kind"] == "action"] if self.flow else self.jobs
        )
        self.keys = self.trace["samples"]
        self.times = [r[0] for r in self.keys]
        self.total = math.ceil(self.length * FPS)
        if self.index((self.total - 1) / FPS) < len(self.frames) - 1:
            self.total += 1
        self.checked = set()
        self.badges = [
            e for e in self.trace["events"] if e["type"] in ("interrupt", "rejected")
        ]

    def index(self, t):
        demand(0 <= t <= self.length + 1e-6, "Outside recorded interval")
        idx = bisect_right(self.stamps, self.zero + int(t * SEC)) - 1
        demand(idx >= 0, "No matching frame")
        return idx

    def exposure(self, t):
        idx = self.index(t)
        if self.last != idx:
            source_id, _, filename, sha = self.frames[idx]
            path = self.root / filename
            if idx not in self.checked:
                demand(
                    path.resolve().is_relative_to(self.root.resolve())
                    and hashfile(path) == sha,
                    f"Changed frame {source_id}",
                )
                self.checked.add(idx)
            with Image.open(path) as im:
                self.pixels = im.convert("RGB")
            self.last = idx
        return self.pixels.copy()

    def at(self, t):
        key = self.keys[bisect_right(self.times, t) - 1]
        voice = previous(self.audio, "start", t)
        job = previous(self.foreground, "sent", t)
        move = previous(self.actions, "first", t)
        badge = previous(self.badges, "at", t)
        return key, voice, job, move, badge

    def top(self, d, t, rate):
        n, scene, engine, _, title = self.title
        logo(d, 57, 54, 1.08)
        text(d, 126, 69, "Skydive StreamRUA", 36, weight=730)
        d.line((487, 54, 487, 84), fill=GRAY, width=1)
        text(d, 518, 69, n, 26, MINT, weight=720)
        text(d, 572, 69, title, 29)
        if self.trace.get("diagnostic"):
            text(d, 910, 69, "LAB   /   Task audit failed", 25, AMBER, weight=720)
        text(d, 1858, 57, stamp(t), 33, right=True, weight=700)
        text(d, 1858, 96, f"{scene}  /  {engine}    {rate:g}×", 22, GRAY, right=True)

    def heard(self, d, t, voice):
        fresh = t < voice["final"]
        color = MINT if voice["v"] == 1 else AMBER
        clause = voice["asr"]
        if "".join(ch for ch in voice["zh"] if ch.isalnum()) == clause:
            clause = voice["zh"]
        translation = voice["en"]
        if fresh:
            clause = next((s for at, s in reversed(voice["partials"]) if at <= t), "")
            translation = "Listening…"
        waveform(d, voice, t, (64, 883), color)
        text(d, 228, 883, f"VOICE  {voice['v']:02d}", 23, color, weight=750)
        text(d, 386, 883, "ASR  /  " + ("LISTENING" if fresh else "FINAL"), 22, WHITE)
        if clause:
            text(d, 61, 944, clause, 48, WHITE, family="han", width=919)
        else:
            text(d, 60, 943, "…", 48, color)
        text(d, 62, 1009, translation, 28, GRAY, width=925, weight=520)

    def telemetry(self, d, t, key, voice, job, move, badge):
        active = move and move["first"] <= t <= move["end"]
        running = (
            job
            and job["kind"] == "action"
            and t < job["end"]
            and job["v"] == voice["v"]
        )
        label = "Holding"
        color = GRAY
        line = move["line"] if move else ""
        role = "LAST DRIVE" if line else ""
        seq = move["q"] if move else None
        if active:
            label, color, role = "Moving", MINT, "DRIVE"
        if running:
            rendered = "".join(s for at, s in job["parts"] if at <= t)
            if not active:
                label, color = "Decoding", LILAC
            elif self.flow:
                label = "Moving + decoding"
            if rendered.strip():
                line = rendered.rstrip().splitlines()[-1]
                seq, role = job["id"], "MODEL"
        if t < voice["final"] and not active:
            label = "Listening"
        if badge and badge["type"] == "interrupt" and badge["at"] <= t < voice["final"]:
            label, role, line, color = "Interrupted", "CANCELLED", badge["line"], AMBER
            seq = badge["q"]
        if (
            badge
            and badge["type"] == "rejected"
            and badge["at"] <= t < badge["at"] + 2.2
        ):
            label, color = "Line rejected", AMBER
            q = self.jobs[badge["q"] - 1]
            seq, role = q["id"], "MODEL"
            received = "".join(s for a, s in q["parts"] if a <= t)
            if received.strip():
                line = received.rstrip().splitlines()[-1]
            if self.flow:
                line = next(
                    (
                        e["line"]
                        for e in self.trace["events"]
                        if e["type"] == "discard" and e["q"] == seq and e["at"] <= t
                    ),
                    line,
                )
        elif (
            job
            and job["raw"].strip() == "END"
            and job["end"] <= t
            and job["v"] == voice["v"]
            and not active
        ):
            label, role, color, line, seq = "Settling", "MODEL", MINT, "END", job["id"]
        x = 1050
        d.ellipse((x, 876, x + 13, 889), fill=color)
        text(d, x + 30, 883, label, 26, color, weight=690)
        text(
            d,
            1857,
            883,
            f"GPT-6.3 Astra    /    STEP {key[1]:04d}",
            22,
            GRAY,
            right=True,
        )
        if line:
            text(d, x, 944, line, 29, WHITE, family="code", width=805)
            text(d, x, 1006, f"{role}   Q{seq:02d}", 21, color, weight=750)
        else:
            text(d, x, 945, "Waiting for the first command", 28, WHITE, weight=530)
        both = self.scene == "twin"
        gap = f"L {key[3][3]:.1f}     R {key[4][3]:.1f}" if both else f"{key[3][3]:.1f}"
        text(d, 1857, 1005, f"Jaw gap   {gap} mm", 22, GRAY, right=True)

    def trace_tool(self, im, t):
        """Mark authored endpoints separately from the measured, trailing TCP."""
        d = ImageDraw.Draw(im, "RGBA")
        past = self.paths["measured"]
        k = bisect_right(self.trail_ts, t)
        earlier = bisect_right(self.trail_ts, t - 1.25)
        for arm in range(1, len(past[0])):
            colour = MINT if arm == 1 else LILAC
            pts = [(r[0], r[arm]) for r in past[earlier:k] if r[arm]]
            if len(pts) < 2 or max(math.dist(p, pts[-1][1]) for _, p in pts) < 16:
                continue
            last = pts[0][1]
            for ts, xy in pts[1:]:
                if math.dist(last, xy) < 1:
                    continue
                alpha = max(0, 1 - (t - ts) / 1.25)
                d.line(
                    (tuple(last), tuple(xy)), fill=(*INK, round(124 * alpha)), width=6
                )
                d.line(
                    (tuple(last), tuple(xy)),
                    fill=(*colour, round(232 * alpha)),
                    width=3,
                )
                last = xy
        for index, (start, end, *points) in enumerate(self.paths["commanded"]):
            cancelled = not self.actions[index]["done"] and t >= end
            elapsed = t - end
            if t < start or elapsed > (1.2 if cancelled else 0.24):
                continue
            opacity = min(1, (t - start) * 12) * (
                1 - max(0, elapsed) / (1.2 if cancelled else 0.24)
            )
            for arm, point in enumerate(points):
                if point is None:
                    continue
                x, y = point
                color = AMBER if cancelled else (MINT, LILAC)[arm]
                r = round(31 + 7 * (1 - opacity))
                for angle in (20, 110, 200, 290):
                    box = (x - r, y - r, x + r, y + r)
                    d.arc(
                        box,
                        angle,
                        angle + 50,
                        fill=(*INK, round(145 * opacity)),
                        width=6,
                    )
                    d.arc(
                        (box[0] + 1, box[1] + 1, box[2] - 1, box[3] - 1),
                        angle,
                        angle + 50,
                        fill=(*color, round(240 * opacity)),
                        width=3,
                    )
                if cancelled:
                    for sign in (-1, 1):
                        d.line(
                            (x - 10, y - sign * 10, x + 10, y + sign * 10),
                            fill=(*AMBER, round(240 * opacity)),
                            width=3,
                        )

    def paint(self, t, rate=1):
        im = self.exposure(t)
        self.trace_tool(im, t)
        fade(im)
        d = ImageDraw.Draw(im)
        self.top(d, t, rate)
        key, voice, job, move, badge = self.at(t)
        self.heard(d, t, voice)
        self.telemetry(d, t, key, voice, job, move, badge)
        d.line((1012, 869, 1012, 1015), fill=(143, 159, 164), width=1)
        # Progress follows the episode clock, even in marked excerpts.
        d.rectangle((62, 1046, 1858, 1049), fill=(71, 86, 91))
        d.rectangle((62, 1046, 62 + round(t / self.length * 1796), 1049), fill=MINT)
        for v in self.audio[1:]:
            x = 62 + round(v["onset"] / self.length * 1796)
            d.rectangle((x - 2, 1042, x + 2, 1053), fill=AMBER)
        return im
