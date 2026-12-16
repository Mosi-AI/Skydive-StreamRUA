"""Render the annotated Chinese film from the three measured v0.1 episodes.

The camera is a second rendering of each recorded MuJoCo state. There is
no optical flow, interpolation between states, or invented command timing.
"""

from __future__ import annotations

from pathlib import Path
import argparse
import bisect
import json
import subprocess
import sys
import wave
from fractions import Fraction
from functools import lru_cache
import av
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.inside.story import (
    lanes,
    DATA,
    MEDIA,
    NARRATION,
    ROOT,
    SLOW,
    audit,
    bindings,
    captions,
    event,
    load,
    require,
    schedule,
    sha,
    signals,
    stills,
    timestamps,
    traces,
    verify_motion,
    voice_origin,
)

W, H = 1920, 1080
PAPER = "#f4f3ed"
INK = "#151f32"
NAVY = "#17233b"
CARD = "#202f49"
MID = "#344660"
SILVER = "#aebed7"
WRITING = "#f7f9ff"
SLATE = "#4d5e72"
HAIR = "#d8dadc"
WASH = "#e6e8eb"
MINT = "#82ecc8"
JADE = "#006857"
BLUE = "#3e44bb"
IRIS = "#a9b4ff"
SOFT = "#e5e7fc"
GOLD = "#ffd183"
RUST = "#a74120"
PEACH = "#ffe4d5"
CORAL = "#ffa089"
SNOW = "#fffefa"
TINT = "#d7f4e7"
BLACK = "#101a2c"
PACK = ROOT / "docs/fonts"
M = W // 2
MONO = "DejaVuSansMono.ttf"
BOLD = "DejaVuSansMono-Bold.ttf"


@lru_cache(maxsize=200)
def face(n, style):
    if style in ("mono", "code"):
        return ImageFont.truetype(BOLD if style == "code" else MONO, n)
    if style == "zh":
        return ImageFont.truetype(str(PACK / "SkydiveHan.ttf"), n)
    f = ImageFont.truetype(str(PACK / "DM-Sans.ttf"), n)
    f.set_variation_by_axes([min(40, max(9, n)), 730 if style == "bold" else 520])
    return f


@lru_cache(maxsize=8000)
def runs(text, size, style):
    parts = []
    for ch in str(text):
        typ = "zh" if ord(ch) >= 0x3000 else style
        if parts and parts[-1][0] == typ:
            parts[-1][1] += ch
        else:
            parts.append([typ, ch])
    return [(typ, s, round(face(size, typ).getlength(s))) for typ, s in parts]


@lru_cache(maxsize=1700)
def glyphs(text, size, style, color):
    parts = runs(text, size, style)
    width = sum(p[2] for p in parts)
    out = Image.new("RGBA", (width + 16, 2 * size + 12))
    d = ImageDraw.Draw(out)
    x = 8
    for typ, s, dx in parts:
        d.text(
            (x, size + 6 + round(size * 0.36)),
            s,
            fill=color,
            font=face(size, typ),
            anchor="ls",
            stroke_width=(1 if size >= 34 and style == "bold" and typ == "zh" else 0),
            stroke_fill=color,
        )
        x += dx
    return out


def label(im, x, y, text, size=30, color=INK, style="normal", *, align="l", w=None):
    text = str(text)
    if not text:
        return 0
    original = size
    if w:
        while sum(p[2] for p in runs(text, size, style)) > w and size > 16:
            size -= 1
        if size < original * 0.66:
            raise ValueError(f"Label too small ({original} to {size}): {text}")
    txt = glyphs(text, size, style, color)
    width = txt.width - 16
    if align == "r":
        x -= width
    elif align == "c":
        x -= width / 2
    if x < -1 or x + width > W + 1:
        raise ValueError(f"Clipped text {text} ({x} to {x + width})")
    im.paste(txt, (round(x) - 8, round(y) - size - 6), txt)
    return width


def bar(im, x, y, w, h, col, r=0):
    d = ImageDraw.Draw(im)
    p = (round(x), round(y), round(x + w - 1), round(y + h - 1))
    if w < 1 or h < 1 or p[2] < p[0] or p[3] < p[1]:
        return
    if r:
        d.rounded_rectangle(p, r, fill=col)
    else:
        d.rectangle(p, fill=col)


def disk(im, x, y, r, col):
    ImageDraw.Draw(im).ellipse((x - r, y - r, x + r, y + r), fill=col)


def path(im, points, color, width=3):
    if len(points) >= 2:
        ImageDraw.Draw(im).line(points, fill=color, width=width, joint="curve")


def badge(im, x, y, text, col=BLUE, bg=SOFT, n=25):
    width = sum(p[2] for p in runs(text, n, "bold")) + 34
    bar(im, x, y - n // 2 - 10, width, n + 20, bg, (n + 20) // 2)
    label(im, x + 17, y, text, n, col, "bold")
    return width


def arrow(im, x, y, x1, col=SLATE):
    path(im, [(x, y), (x1, y)], col, 4)
    path(im, [(x1 - 13, y - 11), (x1, y), (x1 - 13, y + 11)], col, 4)


def fit(im, src, rect, *, scale="contain", alpha=None):
    x, y, w, h = rect
    ratio = (min if scale == "contain" else max)(w / src.width, h / src.height)
    size = (round(src.width * ratio), round(src.height * ratio))
    src = src.resize(size, Image.Resampling.LANCZOS)
    if alpha:
        alpha = alpha.resize(size, Image.Resampling.LANCZOS)
    xp = x + (w - src.width) // 2
    yp = y + (h - src.height) // 2
    im.paste(src, (xp, yp), alpha)


def clamp(x, lo=0.0, hi=1.0):
    return min(hi, max(lo, x))


def ease(x):
    return 1 - (1 - clamp(x)) ** 3


def timecode(ms):
    return "%02d:%02d.%03d" % (ms // 60000, ms // 1000 % 60, ms % 1000)


def raw_name(x):
    return "橙汁" if x == "orange_juice_1" else "牛奶"


def rgb(hexcolor):
    return tuple(bytes.fromhex(hexcolor.lstrip("#")))


def channel(step):
    return {
        "approach": "接近",
        "grip": "闭爪",
        "lift": "提起",
        "carry": "搬运",
        "release": "开爪",
        "lower": "放下",
        "retreat": "撤离",
        "descend": "下探",
        "clear": "避让",
    }.get(step, step)


class Reel:
    def __init__(self, key, rows):
        self.key = key
        self.rows = rows
        self.file = None
        self.last = -1

    def reset(self):
        if self.file:
            self.file.close()
        self.file = av.open(str(MEDIA / ("stage-" + self.key + ".mp4")))
        self.file.streams.video[0].thread_count = 2
        self.reader = self.file.decode(video=0)
        self.last = 12

    @lru_cache(maxsize=10)
    def still(self, step, bg=PAPER, width=960):
        if not self.file or step < self.last:
            self.reset()
        while self.last < step:
            self.frame = next(self.reader)
            self.last += 1
            pts = self.frame.pts * self.frame.time_base * 1000
            require(
                pts == round(self.rows[self.last]["begin_ns"] / 1e6),
                self.key + " stage frame mismatch",
            )
        # The H.264 atlas stores pre-multiplied colour and a separate coverage plane.
        atlas = self.frame.to_image()
        w, h = atlas.width // 2, atlas.height
        color = atlas.crop((0, 0, w, h))
        alpha = (
            atlas.crop((w, 0, w * 2, h))
            .getchannel(0)
            .point(lambda p: 0 if p < 8 else (255 if p > 248 else p))
        )
        ground = Image.new("RGB", (w, h), bg)
        ground.paste((0, 0, 0), (0, 0, w, h), alpha)
        frame = ImageChops.add(color, ground)
        if width != w:
            frame = frame.resize(
                (width, round(h * width / w)), Image.Resampling.LANCZOS
            )
        return frame

    def put(self, im, step, x, y, width, bg=PAPER):
        im.paste(self.still(step, bg, width), (x, y))


def read_clips(paths):
    rows = {}
    for p in paths:
        record = load(p / "record.json")
        require(record["rate"] == 24000, "Narration sample rate")
        for k, r in record["clips"].items():
            rows[k] = dict(
                r,
                source=p / (k + ".wav"),
                speed=record["speed"],
                speaker=record["speaker"],
            )
    for key, zh, en in NARRATION:
        require(rows[key]["zh"] == zh and rows[key]["en"] == en, "Line changed " + key)
        require(sha(rows[key]["source"]) == rows[key]["sha256"], "Audio changed " + key)
    return rows


def assemble(clips, plan, dst):
    samples = np.zeros(plan["duration_ms"] * 24, dtype="<i2")
    for c in plan["cues"]:
        start = c["start"] * 24
        fixture = c["key"] == "voice"
        file = (
            (ROOT / "assets/zh-correction-01.wav")
            if fixture
            else clips[c["key"]]["source"]
        )
        with wave.open(str(file), "rb") as stream:
            n = stream.getnframes()
            x = np.frombuffer(stream.readframes(n), dtype="<i2")
            require(
                len(x) == n and stream.getframerate() == (16000 if fixture else 24000),
                "Speech format",
            )
        if fixture:
            # Preserve the spoken words and silences, convert only the sample rate and gain.
            x = np.rint(
                np.interp(np.arange(round(len(x) * 1.5)) / 1.5, np.arange(len(x)), x)
                * 0.9
            ).astype("<i2")
        require(not samples[start : start + len(x)].any(), "Two voices overlap")
        samples[start : start + len(x)] = x
    with wave.open(str(dst), "wb") as out:
        out.setparams((1, 2, 24000, 0, "NONE", "NONE"))
        out.writeframes(samples.tobytes())


class Movie:
    def __init__(self, path):
        self.file = av.open(str(path), "w", options={"movflags": "+faststart"})
        self.stream = self.file.add_stream("libx264", rate=20)
        self.stream.width, self.stream.height = W, H
        self.stream.pix_fmt = "yuv420p"
        self.tb = Fraction(1, 1000)
        self.stream.time_base = self.tb
        self.stream.codec_context.time_base = self.tb
        self.stream.options = {
            "preset": "fast",
            "crf": "16",
            "threads": "5",
            "bf": "0",
            "g": "60",
            "tune": "animation",
        }

    def put(self, frame, t):
        image = av.VideoFrame.from_image(frame)
        image.pts = t
        image.time_base = self.tb
        for pkt in self.stream.encode(image):
            self.file.mux(pkt)

    def close(self):
        for pkt in self.stream.encode():
            self.file.mux(pkt)
        self.file.close()


class Director:
    def __init__(self, plan):
        self.plan = plan
        self.payload = load(DATA / "decisions.json")
        self.ep = self.payload["episodes"]
        self.traces = traces()
        self.timeline_data = {k: lanes(trace) for k, trace in self.traces.items()}
        self.rows = {k: v["steps"] for k, v in self.traces.items()}
        self.clocks = {
            k: [round(r["begin_ns"] / 1e6) for r in v] for k, v in self.rows.items()
        }
        self.reels = {key: Reel(key, rows) for key, rows in self.rows.items()}
        self.signals = signals(self.traces, self.ep)
        self.d05 = self.ep["D05"]["commands"][1]
        self.revision = self.d05["request_ms"]
        self.motion = verify_motion(self.ep)
        self.engines = load(DATA / "results.json")["measurements"]["D10"]
        self.offsets = {r["key"]: r["start"] for r in plan["cues"]}
        self.fingers = [
            ("橙汁放回桌上", 187, 147, 218, "O"),
            ("夹紧牛奶", 308, 277, 338, "C"),
            ("牛奶送进篮子", 435, 397, 477, "O"),
        ]
        self.amplitude = self.envelope()
        self.grids = {}

    def envelope(self):
        with wave.open(str(ROOT / "assets/zh-correction-01.wav"), "rb") as f:
            x = np.frombuffer(f.readframes(f.getnframes()), "<i2").astype(float)
        rms = np.array([np.sqrt(np.mean(a * a)) for a in np.array_split(x, 98)])
        return (rms / rms.max()) ** 0.6

    @lru_cache(maxsize=12)
    def picture(self, number, version=2):
        row = self.ep["D05"]["commands"][version - 1]
        meta = self.payload["images"][row["rgb_sha256"][number]]
        path = ROOT / "docs" / meta["path"]
        require(sha(path) == meta["sha256"], "Source image")
        return Image.open(path).convert("RGB")

    def src(self, key, t):
        return min(
            len(self.rows[key]) - 1,
            max(13, bisect.bisect_right(self.clocks[key], t) - 1),
        )

    def frame(self, t):
        chapter = next(c for c in self.plan["chapters"] if c["start"] <= t < c["end"])
        self.key = ch = chapter["key"]
        self.clock = t
        self.local = t - chapter["start"]
        self.chapter = chapter
        self.n = ord(ch) - 96
        self.cue = next(
            (c for c in reversed(self.plan["cues"]) if c["start"] <= t), None
        )
        self.cue_id = (
            self.cue["key"]
            if self.cue and self.cue["start"] >= chapter["start"]
            else ch + "1"
        )
        self.phase = int(self.cue_id[1]) if self.cue_id != "voice" else 1
        self.progress = ease((t - self.offsets[self.cue_id]) / 650)
        self.dark = ch in "cfik"
        self.bg = BLACK if self.dark else PAPER
        self.main = WRITING if self.dark else INK
        self.muted = SILVER if self.dark else SLATE
        self.line = MID if self.dark else HAIR
        im = Image.new("RGB", (W, H), self.bg)
        self.header(im)
        getattr(self, "scene_" + ch)(im)
        self.footer(im)
        return im

    def header(self, im):
        x = 76
        for i in range(3):
            path(
                im,
                [(x, 25 + 13 * i), (x + 17, 34 + 13 * i), (x + 34, 25 + 13 * i)],
                MINT if self.dark else JADE,
                5,
            )
        label(im, 132, 48, "Skydive StreamRUA", 34, self.main, "bold")
        bar(im, 495, 31, 2, 34, self.line)
        label(im, 526, 48, "Fast-RUA-4B-SFT", 26, self.muted, "mono")
        label(im, 1135, 48, "LIBERO   /   MuJoCo", 25, self.muted, "bold", align="r")
        label(
            im, 1215, 48, self.chapter["case"], 27, MINT if self.dark else BLUE, "code"
        )
        label(im, 1310, 48, self.chapter["zh"], 27, self.main, "bold", w=435)
        label(im, 1846, 48, f"{self.n:02d}  /  11", 24, self.muted, "mono", align="r")
        bar(im, 74, 94, 1772, 2, self.line)

    def footer(self, im):
        bar(im, 0, 934, W, 146, BLACK)
        bar(im, 0, 934, W, 3, MID)
        bar(im, 0, 934, W * self.clock / self.plan["duration_ms"], 4, MINT)
        for scene in self.plan["chapters"][1:]:
            bar(
                im,
                round(W * scene["start"] / self.plan["duration_ms"]),
                932,
                3,
                9,
                PAPER,
            )
        if self.cue and self.clock < self.cue["end"] + 65:
            text = self.cue["zh"]
            if self.cue["key"] == "voice":
                text = "“" + text + "”"
            label(im, 960, 999, text, 43, WRITING, "bold", align="c", w=1740)
        label(im, 78, 1051, self.chapter["en"], 21, SILVER, "bold")
        run = self.signals["runs"].get(
            self.chapter["case"], "D10   /   4 modes  ×  20 trials"
        )
        label(im, M, 1051, run, 19, SILVER, "mono", align="c")
        label(
            im,
            1845,
            1051,
            timecode(self.clock)[:5]
            + "   /   "
            + timecode(self.plan["duration_ms"])[:5],
            20,
            SILVER,
            "mono",
            align="r",
        )

    def title(self, im, main, caption):
        label(im, 78, 169, main, 54, self.main, "bold", w=1660)
        label(im, 80, 243, caption, 29, self.muted, w=1720)

    def scene_a(self, im):
        t = self.local
        n = self.src("D05", t)
        row = self.rows["D05"][n]
        ver = row["version"]
        req = row["requested"] if t < self.revision else 2
        c = self.ep["D05"]["commands"][ver - 1]
        cmd = self.ep["D05"]["commands"][req - 1]
        self.reels["D05"].put(im, n, 23, 117, 987)
        badge(im, 75, 158, "1×   实速", JADE, TINT, 25)
        label(im, 258, 158, "仿真展示机位", 25, SLATE)
        label(im, 78, 230, f"#{n:03d}", 47, INK, "code")
        label(im, 78, 289, channel(row["phase"]), 31, JADE, "bold")
        bar(im, 995, 124, 850, 776, NAVY, 24)
        label(im, 1038, 173, "脚本模拟用户输入", 26, SILVER)
        badge(im, 1663, 171, f"请求 v{req}", BLACK, GOLD if req == 1 else MINT, 24)
        label(im, 1038, 238, cmd["instruction"], 40, WRITING, "bold", w=768)
        bar(im, 1038, 292, 766, 2, MID)
        label(im, 1038, 335, "Fast-RUA  动作输出", 27, WRITING, "bold")
        label(
            im,
            1800,
            335,
            f"执行 v{ver}   /   20 Hz",
            25,
            MINT if ver == 2 else GOLD,
            "mono",
            align="r",
        )
        lines = c["program"]["lines"]
        for i, line in enumerate(lines):
            y = 395 + 38 * i
            active = row["arm"]["index"] == i
            arrived = c["program"]["start_ms"] + line["decoded_ms"] <= t + 0.5
            if not arrived:
                continue
            done = i < row["arm"]["index"]
            if active:
                bar(im, 1023, y - 18, 790, 38, MINT if ver == 2 else GOLD, 5)
            col = NAVY if active else SILVER if done else WRITING
            label(im, 1041, y, f"{i + 1:02d}", 21, col, "mono")
            label(im, 1115, y, line["text"], 27, col, "code" if active else "mono")
            task = {"O": "开爪", "C": "闭爪", "E": "结束标记"}.get(line["text"], "移动")
            label(im, 1486, y, task, 23, col)
            label(
                im,
                1793,
                y,
                "正在执行" if active else "已执行" if done else "已生成",
                22,
                col,
                align="r",
            )
        if ver == 1:
            bar(im, 1038, 739, 766, 2, MID)
            label(
                im,
                1040,
                788,
                "G   绝对坐标（毫米）      C   闭爪      O   开爪",
                26,
                WRITING,
                w=756,
            )
            label(
                im,
                1040,
                845,
                "新指令还在推理，继续原来的上提动作"
                if req == 2
                else "控制器逐行检查，再计算七维控制量",
                26,
                MINT,
                w=760,
            )
        else:
            label(im, 1041, 881, "程序逐行到达，按当前控制步高亮", 22, SILVER)

    def timeline(self, im, k, t):
        """Six concurrent tracks. Every transition is on the logged clock."""
        timeline = self.timeline_data[k]
        pivot, task = timeline["pivot"], timeline["task"]
        first, last = timeline["first"], timeline["last"]
        red, teal, navy, blue = "#bc411e", "#006f65", "#122f49", "#214dc1"
        pale, soft, smoke, rule = "#dcf4ed", "#ffebe1", "#eef3f7", "#d8e4ea"
        quiet = "#506779"
        voice = k == "D07"
        burst = k == "D08"
        short = "橙汁换牛奶" if k == "D05" else "语音换目标" if voice else "连续改口"

        def x(tick):
            return round(284 + 1558 * clamp((tick - first) / (last - first)))

        def dash(xx, y, y2, color):
            for top in range(y, y2, 14):
                bar(im, xx - 1, top, 3, min(8, y2 - top), color)

        def down(xx, top, bottom, color):
            bar(im, xx - 1, top, 3, bottom - top, color)
            ImageDraw.Draw(im).polygon(
                [(xx - 7, bottom - 7), (xx + 7, bottom - 7), (xx, bottom + 5)],
                fill=color,
            )

        def cell(a, b, y, h, text, fill, color, n=25, gap=5):
            left, right = x(a) + gap, x(b) - gap
            if right - left < 2:
                return
            bar(im, left, y - h / 2, right - left, h, fill, 8)
            if text and right - left > 48:
                label(
                    im,
                    (left + right) // 2,
                    y,
                    text,
                    n,
                    color,
                    align="c",
                    w=right - left - 13,
                )

        white = "#ffffff"
        bar(im, 0, 0, W, 934, white)
        for i, h in enumerate([15, 30, 46, 31, 15]):
            bar(im, 76 + i * 11, 46 - h / 2, 7, h, teal, 4)
        label(im, 148, 45, "Skydive StreamRUA", 34, navy, "bold")
        bar(im, 500, 27, 2, 37, rule)
        label(im, 530, 46, "并行时序   /   Fast-RUA-4B-SFT", 27, quiet)
        label(
            im, 1845, 45, k + "    /    " + short + "   ·   实测", 26, teal, align="r"
        )
        label(
            im,
            74,
            125,
            "新指令先推理，新动作就绪再切换"
            if not burst
            else "连续改口，只有最新版本能接手",
            53,
            navy,
            "bold",
        )
        label(
            im,
            77,
            192,
            "4 × RTX 4090     /     LIBERO + MuJoCo · 20 Hz     /     横轴为相对收件时间，单位毫秒",
            27,
            quiet,
        )
        selected = [row for row in timeline["control"] if row["at"] <= t]
        row = selected[-1] if selected else timeline["control"][0]
        bar(im, 1390, 86, 453, 120, smoke, 14)
        label(im, 1419, 121, "控制步   #" + str(row["step"]), 24, quiet)
        label(im, 1817, 121, f"{t:+.1f} ms", 24, teal, "code", align="r")
        request = 1 + sum(q["t"] <= t for q in timeline["requests"][1:])
        label(
            im,
            1419,
            172,
            "请求 v" + str(request),
            27,
            red if request != row["owner"] else teal,
            "bold",
        )
        arrow(im, 1586, 175, 1645, quiet)
        label(
            im,
            1818,
            172,
            "执行 v" + str(row["owner"]),
            27,
            teal if row["owner"] > 1 else blue,
            "bold",
            align="r",
        )
        bar(im, 76, 226, 1767, 2, rule)
        for idx, (title, below, y) in enumerate(
            [
                ("用户输入", "文字或语音", 321),
                ("实时画面", "就绪帧采样", 413),
                ("持续观察", "GPU 0 / 1", 527),
                ("改口推理", "GPU 2 / 3", 644),
                ("动作检查", "版本与位姿", 743),
                ("机械臂", "连续控制", 836),
            ]
        ):
            label(im, 78, y - 13, title, 29, navy, "bold")
            label(im, 79, y + 20, below, 21, quiet)
        bar(im, x(first), 320, x(last) - x(first), 2, rule)
        if voice:
            cell(first, -249, 321, 53, "v1 先拿橙汁", navy, white)
            cell(-249, 0, 321, 53, "语音转写中", smoke, quiet)
        else:
            cell(first, -12, 321, 53, "v1  把橙汁放进篮子", navy, white)
        if burst:
            third = timeline["requests"][-1]["t"]
            cell(0, third, 321, 53, "v2  拿牛奶", soft, red, 22)
            cell(third, pivot - 30, 321, 53, "v3  还是拿橙汁", pale, teal)
        else:
            cell(
                0,
                pivot - 18,
                321,
                53,
                "v2   " + timeline["requests"][1]["text"],
                soft,
                red,
            )
        include = {j["frame"] for j in timeline["jobs"]}
        need = [r for r in timeline["frames"] if r["step"] in include]
        for f in timeline["frames"]:
            if (
                abs(x(f["at"]) - x(pivot)) > 50
                and abs(x(f["at"]) - x(0)) > 50
                and all(abs(x(f["at"]) - x(other["at"])) >= 100 for other in need)
            ):
                need.append(f)
        for f in sorted(need, key=lambda r: r["at"]):
            tick, n = f["at"], f["step"]
            xx = x(tick)
            target = n in {q["step"] for q in timeline["requests"][1:]}
            fill = pale if target else smoke
            bar(im, xx - 44, 388, 88, 50, fill, 8)
            label(
                im,
                xx,
                413,
                "#" + str(n),
                21,
                teal if target else quiet,
                "code" if target else "mono",
                align="c",
            )
            if target:
                end = 644 if burst and n == timeline["requests"][-1]["step"] else 595
                dash(xx, 439, end - 8, teal)
                down(xx, end - 16, end, teal)
        for job in timeline["jobs"]:
            if job["role"] != "observe":
                continue
            w = job["worker"]
            y = 495 + 56 * w
            dropped = job["discard"] is not None
            st, stop = job["at"], job["receipt"]
            if stop - first < 75 or st > last - 80:
                continue
            text = str(w) + "   复核 v" + str(job["version"])
            if dropped:
                text = str(w) + "   在途复核 v1"
            cell(
                st,
                stop,
                y,
                43,
                text,
                smoke if dropped else "#e6edff",
                quiet if dropped else blue,
                22,
            )
            xx = x(job["available"])
            if x(first) + 2 < xx < x(last) - 2:
                down(xx, 438, y - 25, quiet)
            if dropped:
                arrow(im, x(stop), y, x(stop) + 30, red)
                label(im, x(stop) + 42, y, "过时丢弃", 21, red)
        if voice:
            drop = event(self.traces[k], "dropped_before_forward", seq=37)
            assign = event(self.traces[k], "assigned", seq=37)
            origin = event(self.traces[k], "command", version=2)["received_ns"]
            late = (drop["at_ns"] - origin) / 1e6
            cell(
                (assign["assigned_ns"] - origin) / 1e6,
                late,
                551,
                43,
                "1 · v1",
                soft,
                red,
                21,
            )
            arrow(im, x(late), 551, x(late) + 32, red)
            label(im, x(late) + 55, 551, "过时，未进入前向", 22, red)
        if burst:
            jobs = [job for job in timeline["jobs"] if job["role"] == "command"]
            for j, y in zip(jobs, (619, 668), strict=True):
                good = j["version"] == 3
                cell(
                    j["at"],
                    j["ready"],
                    y,
                    42,
                    "2  生成 v3 橙汁动作" if good else "3  生成 v2 牛奶动作",
                    pale if good else soft,
                    teal if good else red,
                    23,
                )
                for xj in range(x(j["ready"]) + 3, x(j["receipt"]), 11):
                    bar(im, xj, y, 6, 2, teal if good else red)
                label(
                    im,
                    x(pivot) + 39,
                    y,
                    "v3 先到" if good else "v2 延迟送达，丢弃",
                    22,
                    teal if good else red,
                )
        else:
            bar(im, x(first), 607, x(last) - x(first), 73, "#f5f8fa", 11)
            label(
                im,
                x(first) + 24,
                644,
                "两份已预热，优先接收新指令",
                23,
                quiet,
                w=x(0) - x(first) - 45,
            )
            cell(
                task["at"],
                task["ready"],
                644,
                73,
                "2   换牛奶，生成首个路点" if voice else "2   先放回，生成首个路点",
                pale,
                teal,
                25,
            )
            label(im, x(pivot) + 32, 644, "3   待命接收下一条", 24, quiet)
            down(x(task["ready"]), 681, 704, teal)
        cell(first, 0, 743, 62, "v1 已生效", smoke, quiet)
        if burst:
            cell(0, third, 743, 62, "等待 v2", soft, red, 23)
            cell(third, task["ready"], 743, 62, "等待 v3 新动作", soft, red)
        else:
            cell(0, task["ready"], 743, 62, "v2 等待首条动作", soft, red)
        bar(
            im,
            x(task["ready"]),
            713,
            max(2, x(pivot) - x(task["ready"])),
            60,
            "#88d6c4",
            4,
        )
        cell(
            pivot,
            last,
            743,
            62,
            f"v{task['version']}  校验通过，开始执行",
            pale,
            teal,
            23,
        )
        cell(
            first,
            0,
            836,
            65,
            "移向橙汁" if not k == "D05" else "抓起橙汁",
            blue,
            white,
            25,
            0,
        )
        cell(
            0,
            pivot,
            836,
            65,
            "继续原计划，向上提起" if k == "D05" else "继续当前轨迹",
            blue,
            white,
            25,
            0,
        )
        cell(
            pivot,
            last,
            836,
            65,
            "开始放回橙汁" if k == "D05" else "接续牛奶轨迹" if voice else "仍然拿橙汁",
            teal,
            white,
            25,
            0,
        )
        label(im, x(first) + 4, 263, "当前计划执行中", 24, quiet)
        for at, caption, col in [
            (0, "1   收到改口   0 ms", red),
            (pivot, f"2   交接   +{pivot:.1f} ms", teal),
        ]:
            xx = x(at)
            label(im, xx + 12, 263, caption, 24, col, "bold")
            dash(xx, 281, 471, col)
            dash(xx, 579, 895, col)
            dash(xx, 811, 868, white)
            disk(im, xx, 321 if at == 0 else 743, 7, col)
        label(im, 78, 899, "时间", 24, quiet)
        arrow(im, x(first), 899, x(last), quiet)
        for at, col in [(0, red), (pivot, teal)]:
            disk(im, x(at), 899, 6, col)
        # A dark playhead travels over a static time scale. The blocks use the
        # original event bounds, even where the two acceptance clocks nearly coincide.
        px = x(t)
        for lo, hi in (
            (286, 293),
            (351, 384),
            (445, 467),
            (575, 599),
            (690, 708),
            (778, 795),
            (878, 898),
        ):
            bar(im, px - 1, lo, 3, hi - lo, "#537699")
        disk(im, px, 899, 10, navy)
        ImageDraw.Draw(im).polygon([(px - 9, 280), (px + 9, 280), (px, 296)], fill=navy)

    def vision_input(self, im):
        c = self.d05
        self.title(
            im,
            "模型收到的第一条提示词",
            "D05  /  请求 #29 的视觉输入原文。为方便阅读，长行已折行，三个图片标记与上页一致。",
        )
        body = c["prompt"]
        marker = "<|vision_start|><|image_pad|><|vision_end|>"
        left = [
            "<|im_start|>user",
            "场景全图" + marker,
            "候选1" + marker,
            "候选2" + marker,
            "上次任务：" + c["previous"] + "。",
            "手中夹着候选2，若换物，先将它放回原处。",
            "用户最新指令：“" + c["instruction"] + "”。",
            "以最后一次更正为准。",
            "仔细看两张特写，需要执行哪个动作？",
            "仅输出一个数字：",
        ]
        right = [
            digit + " " + text + ("。" if digit == "0" else "；")
            for digit, text in c["tools"].items()
        ]
        tail = ["<|im_end|>", "<|im_start|>assistant", "<think>", "", "</think>"]
        require(
            ("".join(left + right + tail)) == body.replace("\n", ""),
            "Quoted vision prompt",
        )
        bar(im, 78, 290, 1764, 605, NAVY, 16)
        bar(im, 1020, 335, 2, 511, MID)
        for i, line in enumerate(left):
            y = 342 + i * 55
            label(
                im,
                115,
                y,
                line,
                25 if i < 4 else 27,
                IRIS if i < 4 else GOLD if i == 6 else WRITING,
                "mono",
                w=873,
            )
        for i, line in enumerate(right + tail):
            y = 342 + i * 50
            label(
                im,
                1060,
                y,
                line,
                26 if i < 6 else 24,
                MINT if i == 0 else WRITING if i < 6 else IRIS,
                "mono",
                w=754,
            )
        label(im, 1803, 853, "588 tokens", 23, SILVER, "mono", align="r")

    def motion_examples(self, im):
        import textwrap

        p = self.d05["program"]
        pieces = p["prompt"].split("\n\n")
        phase = self.cue_id
        if phase == "e3b":
            self.title(
                im,
                "动作提示词里的固定规则",
                "系统原文   /   仿真夹爪、动作语法、坐标使用方式，以及高度标定",
            )
            top = pieces[0].splitlines()
            tail = pieces[5].splitlines()[0]
            bar(im, 78, 294, 1765, 596, INK, 16)
            y = 343
            for idx, text in enumerate([*top, tail]):
                for line in textwrap.wrap(text, 95, break_long_words=False):
                    label(
                        im,
                        116,
                        y,
                        line,
                        28,
                        [IRIS, WRITING, GOLD, IRIS, MINT][idx],
                        "mono",
                        w=1680,
                    )
                    y += 46
                y += 12
            require(y - 58 < 878, "System panel height")
        elif phase == "e4c":
            self.title(
                im,
                "把换物示例和本轮输出逐行对照",
                "示例给出动作顺序和高度。本轮 XY 坐标由仿真器提供，模型据此生成右侧的 13 行。",
            )
            demo = pieces[4].splitlines()[1:]
            actual = p["text"].splitlines()
            require(len(demo) == len(actual) == 13, "Swap example")
            for j, (rows, name) in enumerate(
                [(demo, "系统提示词中的换物示例"), (actual, "第 29 号请求的实际输出")]
            ):
                x = 78 + 911 * j
                bar(im, x, 286, 850, 614, SOFT if not j else TINT, 16)
                label(im, x + 41, 334, name, 29, BLUE if not j else JADE, "bold")
                for i, line in enumerate(rows):
                    y = 389 + 39 * i
                    label(im, x + 46, y, f"{i + 1:02d}", 21, SLATE, "mono")
                    label(im, x + 141, y, line, 27, INK if not j else JADE, "code")
                    if j:
                        note = (
                            "XY 来自当轮输入"
                            if line.startswith("G")
                            else {"O": "开爪", "C": "闭爪", "E": "结束"}[line]
                        )
                        label(im, x + 791, y, note, 22, SLATE, align="r")
        else:
            idx = 1 if phase == "e4" else 3
            self.title(
                im,
                "四个完整示例使用另一套坐标",
                "动作输入原文    /    "
                + ("示例 1 与 2" if idx == 1 else "示例 3 与 4")
                + "    /    可暂停核对",
            )
            for j in (0, 1):
                x = 78 + 910 * j
                example = pieces[idx + j].splitlines()
                header = textwrap.wrap(example[0], 52, break_long_words=False)
                bar(im, x, 284, 856, 618, NAVY, 15)
                label(im, x + 39, 331, f"EXAMPLE   0{idx + j}", 23, MINT, "code")
                for i, line in enumerate(header):
                    label(im, x + 39, 382 + 35 * i, line, 24, GOLD, "mono", w=770)
                for i, line in enumerate(example[1:]):
                    y = 394 + 35 * len(header) + i * 31
                    label(im, x + 39, y, line, 24, WRITING, "mono")
                    require(y < 888, "Example panel height")

    def scene_b(self, im):
        if self.cue_id == "b5":
            return self.vision_input(im)

        self.title(
            im,
            "手里已经有一盒，下一条指令怎么读？",
            "第 130 步    /    取自同一次模型请求的三张原始输入图，按比例放大",
        )
        bar(im, 78, 295, 800, 600, NAVY, 14)
        fit(im, self.picture(0), (78, 295, 800, 600))
        badge(im, 100, 344, "全景   640 × 480", INK, PAPER, 24)
        c = self.d05
        for i in [1, 2]:
            x = 928 + (i - 1) * 467
            body = c["proposals"][i - 1]
            a, b, r, s = body["crop_xyxy"]
            col = BLUE if i == 1 else RUST
            bg = SOFT if i == 1 else PEACH
            bar(im, x, 295, 446, 355, bg if self.phase >= 2 else WASH, 12)
            fit(im, self.picture(i), (x + 14, 307, 214, 330))
            label(im, x + 247, 370, "候选", 27, SLATE)
            label(im, x + 248, 458, f"0{i}", 84, col, "bold")
            label(
                im,
                x + 248,
                558,
                raw_name(body["body"]) if self.phase >= 3 else "特写",
                37,
                INK,
                "bold",
            )
            if self.phase >= 2:
                d = ImageDraw.Draw(im)
                box = [
                    78 + round(a * 1.25),
                    295 + round(b * 1.25),
                    78 + round(r * 1.25),
                    295 + round(s * 1.25),
                ]
                d.rectangle(box, outline=bg, width=5)
                badge(im, box[0] - 1, box[1] - 26, str(i), SNOW, col, 23)
        label(im, 931, 695, "特写由仿真位置裁出。饮料名称是影片注释。", 28, SLATE)
        bar(im, 928, 742, 912, 153, INK, 12)
        label(im, 962, 788, "上次任务", 25, SILVER)
        label(im, 1170, 788, c["previous"], 32, WRITING, "bold")
        label(im, 962, 850, "当前状态", 25, SILVER)
        label(im, 1170, 850, "手中夹着候选 " + str(c["held"]), 32, GOLD, "bold")

    def scene_c(self, im):
        if self.phase <= 2 or self.cue_id == "c4b":
            if self.cue_id == "c4b":
                t = -149 + 285 * clamp((self.clock - self.offsets["c4b"]) / 4140)
            else:
                t = -405 + 1150 * clamp(
                    self.local / (self.offsets["c3"] - self.chapter["start"])
                )
            return self.timeline(im, "D05", t)

        self.title(
            im,
            "四张卡上，谁收到了新的指令？",
            "同一份 Fast-RUA-4B 权重，四个常驻副本。编号按本次调度器记录。",
        )
        step = self.phase
        # Original requests occupy one pane. The foreground and review lanes on
        # the right are the actual logical assignments of this episode.
        bar(im, 78, 303, 784, 570, CARD, 17)
        label(im, 115, 355, "指令入口", 28, SILVER, "bold")
        label(im, 804, 355, "D05   /   #130", 25, IRIS, "mono", align="r")
        label(im, 115, 426, "把橙汁放回原处，", 42, WRITING, "bold")
        label(im, 115, 489, "改把牛奶放进篮子。", 42, WRITING, "bold")
        label(im, 115, 556, "本回合由脚本触发   ·   文字", 26, SILVER)
        bar(im, 115, 603, 707, 2, MID)
        label(im, 116, 657, "请求版本", 26, SILVER)
        label(im, 472, 657, "执行版本", 26, SILVER)
        label(
            im,
            115,
            730,
            "v2" if step >= 2 else "v1",
            68,
            MINT if step >= 2 else GOLD,
            "code",
        )
        label(im, 474, 730, "v1", 68, GOLD, "code")
        label(im, 114, 826, "请求 #29    /    新动作通过检查前，继续上提", 26, WRITING)
        for i in [2, 3, 0, 1]:
            y = {2: 302, 3: 432, 0: 563, 1: 693}[i]
            active = i == 2 and step >= 5
            col = MINT if active else CARD
            bar(im, 1015, y, 829, 110, col, 12)
            label(im, 1048, y + 55, "W" + str(i), 41, NAVY if active else IRIS, "code")
            purpose = [
                "观察  ·  复核新画面",
                "观察  ·  复核新画面",
                "前台  ·  处理用户指令",
                "前台  ·  并发改口",
            ][i]
            label(
                im,
                1185,
                y + 55,
                purpose,
                30,
                NAVY if active else WRITING,
                "bold",
                w=370,
            )
            right = (
                ["#2  #4  #6", "#3  #5  #7", "#1 → #29", "本次空闲"][i]
                if step >= 4
                else "4B"
            )
            if i == 2 and step == 4:
                right = "#1"
            label(
                im,
                1803,
                y + 55,
                right,
                25,
                NAVY if active else SILVER,
                "mono",
                align="r",
            )
        if step >= 5:
            arrow(im, 864, 360, 1005, MINT)
            disk(im, 875 + round(self.progress * 110), 360, 8, MINT)
        label(
            im,
            1015,
            853,
            "管道    文字 + 状态    →    全景 RGB + 两张特写 RGB"
            if step >= 6
            else "分派到 W2 只用 0.36 ms    ·    第 130 步画面在 83 ms 后就绪"
            if step >= 5
            else "前台接收改口，观察副本可以并行工作",
            26,
            MINT if step >= 5 else SILVER,
            w=824,
        )

    def scene_d(self, im):
        self.title(
            im,
            "先选一个编号",
            "文字、全景和两张特写一起送入模型。条形长度表示候选分数，分数越高，模型越倾向这一项。",
        )
        c = self.d05
        bar(im, 78, 292, 675, 603, NAVY, 17)
        label(im, 118, 351, "视觉请求   /   588 tokens", 27, SILVER, "bold")
        label(im, 118, 420, "“把橙汁放回原处，", 38, WRITING, "bold")
        label(im, 118, 478, "  改把牛奶放进篮子。”", 38, WRITING, "bold")
        for i in range(3):
            fit(
                im,
                self.picture(i),
                [(118, 546, 300, 225), (437, 546, 130, 225), (580, 546, 130, 225)][i],
            )
        label(im, 268, 809, "全景", 24, SILVER, align="c")
        label(im, 502, 809, "候选 1", 24, MINT, align="c")
        label(im, 645, 809, "候选 2", 24, GOLD, align="c")
        label(im, 120, 864, "实测视觉前向    " + f"{c['forward_ms']:.1f} ms", 24, MINT)
        label(im, 795, 323, "允许的选项", 27, SLATE, "bold")
        label(im, 1833, 323, "Logit", 27, SLATE, "bold", align="r")
        done = self.phase >= 2
        for j, (num, meaning) in enumerate(c["tools"].items()):
            y = 391 + 71 * j
            picked = num == c["selected"] and done
            col = JADE if picked else SLATE
            if picked:
                bar(im, 785, y - 31, 1057, 62, TINT, 7)
            label(im, 807, y, num, 31, col, "code")
            label(
                im,
                871,
                y,
                meaning,
                26,
                col if picked else INK,
                "bold" if picked else "normal",
                w=592,
            )
            n = c["logits"][num]
            w = 205 * n / max(c["logits"].values())
            if done:
                bar(
                    im,
                    1490,
                    y - 6,
                    w * (self.progress if self.phase == 2 else 1),
                    12,
                    JADE if picked else "#939fb4",
                    5,
                )
                label(im, 1824, y, f"{n:.2f}", 25, col, "mono", align="r")
        bar(im, 786, 807, 1057, 89, INK, 11)
        label(im, 813, 851, "首选输出", 25, SILVER)
        label(im, 1001, 851, c["raw_top_text"] if done else "…", 44, MINT, "code")
        label(
            im,
            1121,
            851,
            "先放回，再取候选 1" if done else "等待推理结果",
            30,
            WRITING,
            "bold",
        )
        label(
            im,
            1806,
            851,
            f"分差  {c['margin']:.2f}" if done else "",
            25,
            MINT,
            "mono",
            align="r",
        )

    def scene_e(self, im):
        if self.cue_id in ("e3b", "e4", "e4b", "e4c"):
            return self.motion_examples(im)

        c = self.d05
        p = c["program"]
        task = (
            p["prompt"]
            .split("<|im_start|>user\n")[-1]
            .split("<|im_end|>")[0]
            .splitlines()
        )
        if self.phase == 6:
            self.title(
                im,
                "新指令来了，哪些计算可以省？",
                "这一次动作推理复用了系统提示的固定前缀。视觉推理使用本次画面。",
            )
            cache = self.motion["cache"]
            hit = cache["reused_tokens"]
            total = p["prompt_tokens"]
            fixed = cache["fixed_tokens"]
            bar(im, 81, 325, 1758, 492, NAVY, 21)
            label(im, 133, 393, "第 29 号请求    /    动作提示词", 32, WRITING, "bold")
            label(im, 1789, 393, f"{total} tokens", 33, WRITING, "code", align="r")
            width = 1645
            cut = round(width * hit / total)
            end = round(width * fixed / total)
            bar(im, 136, 469, width, 104, MID, 7)
            bar(im, 136, 469, round(cut * self.progress), 104, MINT, 7)
            if self.progress > 0.92:
                label(im, 165, 518, str(hit) + "  已复用", 38, INK, "bold")
            bar(im, 136 + cut + 5, 469, end - cut - 6, 104, IRIS, 7)
            bar(im, 136 + end + 5, 469, width - end - 5, 104, GOLD, 7)
            label(
                im,
                136 + end + 28,
                518,
                str(total - fixed) + "  当轮输入",
                25,
                INK,
                "bold",
            )
            label(im, 135, 645, "KV 缓存和循环状态", 36, MINT, "bold")
            label(im, 135, 716, "固定规则与示例   /   64 个 token 一组", 28, WRITING)
            label(im, 135, 770, "命中前八组，不重复计算相同前缀", 27, SILVER)
            label(
                im,
                1060,
                645,
                "仍需计算  " + str(total - hit) + "  个 token",
                34,
                GOLD,
                "bold",
            )
            label(
                im,
                1060,
                716,
                f"剩余固定内容 {fixed - hit}   +   新任务 {total - fixed}",
                28,
                WRITING,
            )
            label(im, 1060, 770, "每轮输入的物体位置与选定目标都在这里", 27, SILVER)
            label(
                im,
                84,
                873,
                "缓存中保留的是计算状态。当前的动作文本仍由模型生成。",
                27,
                SLATE,
            )
            return
        self.title(
            im,
            "目标坐标从哪来？",
            "运行程序把选中的目标和仿真测量值写进第二条提示词。下面是当轮输入的原文。",
        )
        bar(im, 76, 296, 950, 588, INK, 17)
        label(im, 117, 345, "USER    /    MOTION INPUT", 24, IRIS, "code")
        for i, line in enumerate(task[:-1]):
            y = 423 + i * 62
            label(
                im,
                117,
                y,
                line,
                29,
                MINT if self.phase == 2 else WRITING,
                "mono",
                w=861,
            )
        bar(im, 117, 659, 861, 2, MID)
        goal = task[-1]
        phrase = [
            "Goal: Swap in ONE continuous program.",
            "Return held carton 2 to its home and put",
            "carton 1 in the basket. No E between placements.",
        ]
        require(" ".join(phrase) == goal, "Task quotation")
        for i, line in enumerate(phrase):
            label(im, 117, 712 + i * 55, line, 28, GOLD, "mono", w=863)
        x = 1080
        if self.phase <= 2:
            label(im, x, 334, "用户说的是", 26, SLATE)
            label(im, x, 409, "“把橙汁放回原处，", 41, INK, "bold")
            label(im, x, 471, "  改把牛奶放进篮子。”", 41, INK, "bold")
            for i, (name, value) in enumerate(
                [
                    ("夹爪位置   XYZ", "149    30    213"),
                    ("候选 1   牛奶", "-125   -239"),
                    ("候选 2   橙汁原位", "150     30"),
                    ("目的地   篮子", "-1    263"),
                ]
            ):
                y = 584 + i * 73
                bar(im, x, y - 38, 756, 2, HAIR)
                label(im, x + 3, y, name, 29, SLATE)
                label(im, 1827, y, value + "  mm", 29, JADE, "code", align="r")
        elif self.phase == 3:
            label(im, x, 334, "提示词指定的六种高度", 34, INK, "bold")
            for i, (name, value) in enumerate(
                [
                    ("靠近纸盒", 237),
                    ("闭爪抓取", 100),
                    ("提起与搬运", 286),
                    ("放入篮子", 115),
                    ("放回桌面", 98),
                    ("松爪后撤离", 300),
                ]
            ):
                y = 438 + i * 75
                label(im, x, y, name, 29, INK)
                bar(im, x + 232, y - 9, 330, 19, WASH, 8)
                bar(im, x + 232, y - 9, 330 * self.progress * value / 300, 19, BLUE, 8)
                label(im, 1830, y, f"{value} mm", 30, BLUE, "code", align="r")

        else:
            label(im, x, 334, "这次模型实际生成的程序", 32, INK, "bold")
            for j, line in enumerate(p["lines"]):
                y = 401 + j * 39
                label(im, x, y, f"{j + 1:02d}", 24, SLATE, "mono")
                label(
                    im,
                    x + 83,
                    y,
                    line["text"],
                    26,
                    JADE if j in (0, 1, 4, 5, 8, 9) else INK,
                    "code",
                )
                label(
                    im,
                    1831,
                    y,
                    f"{line['decoded_ms']:.1f} ms",
                    22,
                    SLATE,
                    "mono",
                    align="r",
                )

    def scene_f(self, im):
        times = self.signals["d05_ms"]
        t = min(self.local / SLOW, times["commit"])
        r = self.rows["D05"]
        start = event(self.traces["D05"], "command", version=2)["received_ns"]
        n = max(
            i
            for i in range(130, 141)
            if i == 130 or r[i]["begin_ns"] - start <= t * 1e6 + 550
        )
        self.reels["D05"].put(im, n, 23, 180, 776, BLACK)
        badge(im, 77, 148, "1/40×   放慢", INK, GOLD, 24)
        label(im, 312, 148, "按实测间隔逐帧展示", 24, SILVER)
        label(im, 79, 226, "#" + str(n), 44, WRITING, "code")
        label(
            im,
            79,
            287,
            "执行 v" + str(r[n]["version"]),
            31,
            MINT if n == 140 else GOLD,
            "bold",
        )
        label(im, 833, 163, "收到第二条指令后", 30, SILVER)
        label(im, 1825, 170, f"+{t:06.1f} ms", 57, MINT, "code", align="r")
        marks = [
            ("assigned", "第 29 号请求分派给 W2"),
            ("snapshot", "第 130 步的画面就绪"),
            ("forward", "开始视觉推理"),
            ("selected", "视觉选择完成    →    候选 1"),
            ("first", "第一条动作生成完毕"),
            ("returned", "模型进程返回首个路点"),
            ("receipt", "控制端收到首个路点"),
            ("validated", "版本、路点和夹持检查通过"),
            ("commit", "新版本首次控制机械臂"),
        ]
        last = max([i for i, (k, _) in enumerate(marks) if times[k] <= t] + [-1])
        for i, (key, text) in enumerate(marks):
            y = 239 + i * 52
            arrived = times[key] <= t
            if i == last:
                bar(im, 810, y - 25, 1024, 50, MINT, 6)
            col = NAVY if i == last else WRITING if arrived else "#9aaac2"
            label(im, 841, y, f"{times[key]:7.2f}", 24, col, "mono")
            disk(im, 1029, y, 6, MINT if arrived and i != last else col)
            label(im, 1060, y, text, 26, col, "bold" if i == last else "normal")
        offset = self.d05["program"]["start_ms"] - self.revision
        tokens = bisect.bisect_right(self.motion["token_ns"], round((t - offset) * 1e6))
        first = self.d05["program"]["lines"][0]
        nline = first["token_end"]
        require(nline == len(first["text"]) + 1, "First line token boundaries")
        shown = (first["text"] + "↵")[: min(nline, tokens)]
        bar(im, 818, 705, 1016, 71, CARD, 9)
        label(im, 850, 741, "首条动作", 25, SILVER)
        label(im, 1042, 741, shown or "…", 33, MINT, "code")
        label(
            im,
            1795,
            741,
            f"{min(nline, tokens):2d} / {nline} tokens",
            24,
            WRITING,
            "mono",
            align="r",
        )
        label(
            im, 80, 768, "夹爪高度   " + f"{1000 * r[n]['eef'][2]:.1f} mm", 28, WRITING
        )
        for j in range(131, 141):
            x = 77 + (j - 131) * 178
            used = j <= n
            bar(im, x, 817, 164, 74, (GOLD if j < 140 else MINT) if used else CARD, 11)
            label(
                im,
                x + 82,
                853,
                "#" + str(j),
                32,
                NAVY if used else SILVER,
                "code",
                align="c",
            )

    def scene_g(self, im):
        p = self.d05["program"]
        r = self.rows["D05"]
        if self.cue_id == "g4":
            self.title(
                im,
                "控制器没有等到最后一行",
                "动作生成时间按 1/3 倍速展开。第一条完整指令通过检查后，剩余指令继续流式到达。",
            )
            clock = min(p["total_ms"], max(0, (self.clock - self.offsets["g4"]) / 3))
            bar(im, 77, 293, 894, 601, NAVY, 18)
            for i, line in enumerate(p["lines"]):
                y = 339 + 43 * i
                label(im, 111, y, f"{i + 1:02d}", 22, SILVER, "mono")
                if clock >= line["decoded_ms"]:
                    label(
                        im,
                        194,
                        y,
                        line["text"],
                        28,
                        MINT if i == 0 else WRITING,
                        "code",
                    )
                    label(
                        im,
                        930,
                        y,
                        f"{line['decoded_ms']:.1f} ms",
                        24,
                        GOLD if i == 0 else SILVER,
                        "mono",
                        align="r",
                    )
                else:
                    bar(im, 198, y - 1, 717, 2, MID)
            ready = sum(s["decoded_ms"] <= clock for s in p["lines"])
            label(im, 1034, 350, "完整动作行数", 30, SLATE)
            label(im, 1030, 462, f"{ready:02d} / 13", 91, INK, "code")
            label(
                im, 1035, 558, "动作推理用时    " + f"{clock:.0f} ms", 31, JADE, "bold"
            )
            bar(im, 1035, 633, 760, 22, WASH, 11)
            bar(im, 1035, 633, 760 * clock / p["total_ms"], 22, JADE, 11)
            x = 1035 + 760 * p["first_control_ms"] / p["total_ms"]
            bar(im, x, 608, 5, 72, RUST)
            label(im, 1035, 726, "第 140 步接手时，已完整生成 1 行", 31, RUST, "bold")
            label(
                im,
                1035,
                802,
                "首步执行  231.5 ms     /     全部生成  1,721.5 ms",
                26,
                SLATE,
                w=805,
            )
            label(im, 1035, 856, "这里从动作推理开始计时", 25, SLATE)
            return
        self.title(
            im,
            "路点相同，接手的是另一条指令",
            "旧版的第四行和新版的第一行都要求继续上提。交接之后，旧版提交了 0 步。",
        )
        for i, k in enumerate([139, 140]):
            x = 78 + 908 * i
            c = self.ep["D05"]["commands"][i]
            line = c["program"]["lines"][r[k]["arm"]["index"]]
            bg = PEACH if i == 0 else TINT
            col = RUST if i == 0 else JADE
            bar(im, x, 301, 857, 389, bg, 14)
            label(im, x + 39, 366, f"#{k}    v{i + 1}", 43, col, "code")
            label(
                im,
                x + 807,
                366,
                f"请求 #{c['seq']}    /    第 {line['index'] + 1} 行",
                26,
                col,
                align="r",
            )
            label(im, x + 37, 461, line["text"], 47, INK, "code")
            for j, (key, title, unit) in enumerate(
                [
                    ("eef", "位置", "mm"),
                    ("velocity", "速度", "mm/s"),
                    ("acceleration", "加速度", "mm/s²"),
                ]
            ):
                y = 540 + j * 52
                label(im, x + 39, y, title, 27, SLATE)
                label(
                    im,
                    x + 244,
                    y,
                    "  ".join(f"{u * 1000:7.2f}" for u in r[k][key]),
                    26,
                    INK,
                    "mono",
                )
                label(im, x + 810, y, unit, 25, SLATE, align="r")
        bar(im, 78, 744, 1765, 135, NAVY, 16)
        if self.phase == 1:
            label(im, 118, 812, "版本 v2  有效", 31, MINT, "bold")
            label(im, 555, 812, "目标在工作空间内", 31, MINT, "bold")
            label(im, 1099, 812, "双指垫仍夹持橙汁", 31, MINT, "bold")
            label(im, 1801, 812, "+470.6 ms", 29, WRITING, "mono", align="r")
        elif self.phase == 2:
            label(im, 116, 812, "交接起点", 30, GOLD, "bold")
            label(im, 422, 812, "#139 的实测位置、速度和加速度", 32, WRITING, "bold")
            arrow(im, 1136, 814, 1286, MINT)
            label(im, 1350, 812, "平滑衔接新轨迹", 31, MINT, "bold")
        else:
            label(im, 111, 814, "471.2 ms", 48, MINT, "code")
            label(im, 505, 812, "收件到接手", 30, WRITING, "bold")
            label(im, 896, 812, "20.9 ms", 43, GOLD, "code")
            label(im, 1259, 812, "模型返回到首次执行", 30, WRITING, "bold")

    def scene_h(self, im):
        r = self.rows["D05"]
        if self.phase in [1, 5]:
            self.title(
                im,
                "一条指令，多个控制步",
                "D05   /   同一回合的三个时刻。下方给出操作生效的第一步。",
            )
            for i, (label_name, step, first, last, op) in enumerate(self.fingers):
                x = 77 + i * 598
                bar(im, x, 297, 570, 598, SNOW, 14)
                self.reels["D05"].put(im, step, x + 12, 333, 546, SNOW)
                badge(im, x + 23, 341, f"#{step}", JADE, TINT, 27)
                label(im, x + 273, 740, label_name, 34, INK, "bold", align="c")
                bar(im, x + 48, 790, 474, 2, HAIR)
                label(im, x + 42, 839, "模型  " + op, 29, JADE, "bold")
                label(
                    im,
                    x + 521,
                    839,
                    "夹爪  " + f"{r[step]['action'][6]:+.0f}",
                    27,
                    SLATE,
                    "mono",
                    align="r",
                )
            return
        title, step, first, last, op = self.fingers[self.phase - 2]
        elapsed = max(0, self.clock - self.offsets[self.cue_id])
        n = min(last, self.src("D05", self.clocks["D05"][first] + elapsed))
        row = r[n]
        action = row["action"]
        self.reels["D05"].put(im, n, 22, 139, 940)
        badge(im, 76, 165, "1×  片段" if n < last else "定格", JADE, TINT, 25)
        label(im, 266, 166, f"#{n}", 30, SLATE, "code")
        label(im, 75, 260, title, 43, INK, "bold")
        bar(im, 967, 139, 876, 746, NAVY, 17)
        label(im, 1011, 195, "Fast-RUA  原始指令", 26, SILVER)
        line = self.d05["program"]["lines"][row["arm"]["index"]]
        label(
            im,
            1796,
            195,
            f"#{row['arm']['seq']}    /    第 {line['index'] + 1} 行",
            25,
            SILVER,
            align="r",
        )
        label(im, 1008, 281, line["text"], 50, MINT, "code")
        label(im, 1793, 281, channel(row["phase"]), 31, WRITING, "bold", align="r")
        bar(im, 1008, 355, 789, 2, MID)
        label(im, 1008, 415, "控制器交给 env.step 的七个数", 30, WRITING, "bold")
        for i, (tag, vals) in enumerate(
            [("平移", action[:3]), ("旋转", action[3:6]), ("夹爪", action[6:])]
        ):
            y = 488 + 65 * i
            label(im, 1009, y, tag, 26, SILVER)
            for j, a in enumerate(vals):
                label(
                    im,
                    1170 + 215 * j,
                    y,
                    f"{a:+.4f}",
                    30,
                    GOLD if i == 2 else WRITING,
                    "mono",
                )
            if i == 2:
                label(
                    im,
                    1798,
                    y,
                    "闭合" if vals[0] > 0 else "张开",
                    27,
                    GOLD,
                    "bold",
                    align="r",
                )
        bar(im, 1008, 684, 789, 2, MID)
        grip = next(
            (raw_name(k) for k, v in row["contacts"].items() if v["grasp"]), None
        )
        label(im, 1009, 742, "双指垫夹持", 27, SILVER)
        label(im, 1797, 742, grip or "无", 32, MINT, "bold", align="r")
        label(
            im,
            1009,
            818,
            f"第 {step} 步开始执行 {op}    /    这里的数值保留四位小数",
            25,
            IRIS,
        )

    def scene_i(self, im):
        if self.phase in (2, 3):
            tick = self.clock - self.offsets["i2"]
            return self.timeline(
                im,
                "D08",
                -155 + 880 * clamp(tick / (self.offsets["i4"] - self.offsets["i2"])),
            )

        c = self.ep["D08"]["commands"]
        ref = c[1]["request_ms"]
        receipt = c[2]["request_ms"] - ref
        c[1]["discard_ms"] - ref
        accepted = c[2]["commit_ms"] - ref
        a = self.offsets["i2"]
        b = self.offsets["i5"] + 1240
        if self.phase == 1:
            t = 0
        else:
            t = clamp((self.clock - a) / (b - a)) * accepted
        if self.phase == 6:
            self.title(
                im,
                "第 42 步，v1 直接交给 v3",
                "D08    /    回到首次接手后的实速片段。第二版没有控制任何一步。",
            )
            n = self.src(
                "D08", c[2]["commit_ms"] + max(0, self.clock - self.offsets["i6"])
            )
            self.reels["D08"].put(im, n, 68, 252, 827, BLACK)
            label(im, 975, 389, f"#{n:03d}   /   v3", 48, MINT, "code")
            label(im, 975, 498, c[2]["instruction"], 40, WRITING, "bold")
            label(
                im,
                975,
                634,
                "v2    " + c[1]["program"]["lines"][0]["text"],
                36,
                CORAL,
                "mono",
            )
            label(im, 1820, 636, "已丢弃", 29, CORAL, align="r")
            label(
                im,
                975,
                731,
                "v3    " + c[2]["program"]["lines"][0]["text"],
                36,
                MINT,
                "mono",
            )
            label(im, 1820, 731, "已接手", 29, MINT, align="r")
            return
        self.title(
            im,
            "第二版还在推理，第三版就来了",
            "另一次实测 D08    /    按比例展开请求时序。测试器暂扣 v2 的真实回复，直到 v3 先行送达。",
        )
        x0, x1 = 361, 1812

        def axis(ms):
            return x0 + (x1 - x0) * clamp(ms / 710)

        for i in range(8):
            x = axis(i * 100)
            label(im, x, 334, f"{i * 100}", 21, SILVER, "mono", align="c")
            bar(im, x, 370, 1, 338, MID)
        label(im, 86, 334, "时间  /  ms", 26, SILVER)
        for i, (v, worker, color) in enumerate(((2, 3, CORAL), (3, 2, MINT))):
            row = c[i + 1]
            y = 438 + i * 188
            start = row["request_ms"] - ref
            end = row["returned_ms"] - ref
            rec = row["receipt_ms"] - ref
            label(im, 88, y, f"v{v}  /  W{worker}", 34, color, "code")
            label(
                im,
                88,
                y + 63,
                "换成牛奶" if i == 0 else "还是橙汁",
                29,
                WRITING,
                "bold",
            )
            label(
                im, axis(start) + 1, y - 41, f"+{start:.1f} ms    收到请求", 22, color
            )
            bar(im, axis(start), y, axis(end) - axis(start), 43, MID, 9)
            if t > start:
                bar(im, axis(start), y, axis(min(t, end)) - axis(start), 43, color, 9)
            if t > end:
                for x in range(round(axis(end)) + 4, round(axis(min(t, rec))), 17):
                    bar(im, x, y + 13, 9, 15, color)
            disk(im, round(axis(rec)), y + 21, 12, color)
            label(im, axis(start) + 2, y + 84, f"+{end:.1f} ms   模型返回", 23, SILVER)
            label(
                im, 1818, y + 84, f"+{rec:.2f} ms   送达", 23, color, "bold", align="r"
            )
        bar(im, axis(t) - 1, 359, 3, 372, WRITING)
        bar(im, 78, 763, 1767, 122, CARD, 14)
        if t < receipt:
            msg = "v2   W3 在处理换牛奶的指令"
        elif self.phase < 4:
            msg = "v3   W2 收到新指令，W3 还在处理上一次请求"
        elif self.phase == 4:
            msg = "实线为收到请求到模型返回，虚线为返回到控制端收件"
        else:
            msg = "v3 先送达。v2 到达后，版本检查拦截了旧指令。"
        label(im, 112, 821, msg, 30, WRITING, "bold", w=1228)
        label(im, 1800, 821, f"+{t:.1f} ms", 39, MINT, "code", align="r")

    def scene_j(self, im):
        if self.phase >= 4:
            tick = self.clock - self.offsets["j5"]
            return self.timeline(
                im, "D07", clamp(tick * (0.055 if tick < 0 else 0.080), -415, 785)
            )

        trace = self.traces["D07"]
        t = self.clock - voice_origin(self.plan, trace)
        n = self.src("D07", t)
        row = self.rows["D07"][n]
        events = trace["events"]
        start = event(trace, "voice_start")["at_ns"] / 1e6
        end = event(trace, "voice_end")["at_ns"] / 1e6
        final = event(trace, "voice_final")["at_ns"] / 1e6
        self.reels["D07"].put(im, n, 15, 165, 947)
        badge(
            im,
            77,
            165,
            "实速片段" if 0 <= t < self.clocks["D07"][-1] else "定格",
            JADE,
            TINT,
            25,
        )
        label(im, 270, 166, "展示机位   /   D07", 25, SLATE)
        label(im, 79, 251, "#" + str(n), 39, INK, "code")
        label(im, 79, 321, "执行 v" + str(row["version"]), 30, JADE, "bold")
        label(im, 980, 212, "边说边改", 50, INK, "bold")
        label(im, 982, 293, "本地 ASR   /   离线合成的中文测试音频", 28, SLATE)
        progress = clamp((t - start) / (end - start))
        for i, a in enumerate(self.amplitude):
            h = max(3, round(120 * a))
            bar(
                im,
                982 + 8.62 * i,
                443 - h / 2,
                5,
                h,
                JADE if i < progress * len(self.amplitude) else "#b1bec3",
                3,
            )
        bar(im, 974, 566, 861, 155, NAVY, 15)
        transcript = [
            e
            for e in events
            if e["event"] in {"voice_partial", "voice_final"} and e["at_ns"] / 1e6 <= t
        ]
        state = (
            "定稿已提交" if t >= final else "转写中" if t >= start else "等待语音输入"
        )
        label(im, 1013, 610, state, 25, MINT)
        label(im, 1784, 610, "42 个音频块   /   4.14 s", 24, SILVER, align="r")
        label(
            im,
            1013,
            673,
            transcript[-1]["text"] if transcript else "…",
            36,
            WRITING,
            "bold",
        )
        if t >= final:
            label(im, 979, 795, "音频结束到定稿", 26, SLATE)
            label(im, 979, 861, f"{final - end:.1f} ms", 39, INK, "code")
        if t >= end + 791.3:
            label(im, 1430, 795, "音频结束到实际转向", 26, SLATE)
            label(im, 1430, 861, "791.2 ms", 39, JADE, "code")

    def scene_k(self, im):
        if self.phase <= 3:
            self.title(
                im,
                "更早转向，和一直在动，是两个问题",
                "D10 同机配对实测    /    每种调度 20 次。控制间隔统计从改口前一步到转向后第五步。",
            )
            for i, (lab, key) in enumerate(
                (
                    ("串行", "serial-1"),
                    ("单卡按需", "event-1"),
                    ("单卡流式", "stream-1"),
                    ("四卡流式", "stream-4"),
                )
            ):
                row = self.engines[key]
                y = 430 + i * 94
                active = i == 3
                col = MINT if active else WRITING
                if active:
                    bar(im, 79, y - 39, 1767, 82, CARD, 14)
                label(im, 113, y, lab, 32, col, "bold")
                label(im, 511, y, f"{row['success']} / 20", 29, col, "mono", align="r")
                label(
                    im,
                    846,
                    y,
                    f"{row['turn_ms']['p50']:.1f}",
                    31,
                    col,
                    "mono",
                    align="r",
                )
                label(
                    im,
                    1124,
                    y,
                    f"{row['turn_ms']['p95']:.1f}",
                    31,
                    col,
                    "mono",
                    align="r",
                )
                gap = row["control_gap_ms"]["max"]
                bar(
                    im,
                    1230,
                    y - 12,
                    gap * 0.76,
                    25,
                    MINT if active else GOLD if i == 0 else IRIS,
                    7,
                )
                label(im, 1810, y, f"{gap:.1f}", 31, col, "mono", align="r")
            for x, text in [
                (511, "通过"),
                (846, "转向中位数"),
                (1124, "转向 p95"),
                (1810, "窗口最长步间隔  /  ms"),
            ]:
                label(im, x, 337, text, 28, SILVER, align="r")
            bar(im, 81, 377, 1760, 2, MID)
            label(
                im,
                91,
                835,
                "四卡    20 / 20    ·    窗口内 0 次停顿    ·    0 次版本错误    ·    模型返回到接手 p95 为 33.8 ms",
                29,
                MINT,
                "bold",
                w=1730,
            )
            return
        self.reels["D05"].put(im, 479, 30, 138, 908, BLACK)
        label(im, 81, 182, "D05   /   结尾定格", 26, SILVER)
        label(im, 945, 205, "谁在控制机械臂？", 53, WRITING, "bold")
        for i, (who, task) in enumerate(
            [
                ("脚本", "在指定的物理事件发生时发出用户指令"),
                ("仿真器和提示词", "提供定位、坐标、标定高度和动作示例"),
                ("Fast-RUA-4B", "选目标，生成路点和开合指令"),
                ("控制器", "检查每一行，按 20 Hz 跟踪执行"),
            ]
        ):
            y = 337 + 123 * i
            label(im, 952, y, who, 30, MINT if i == 2 else IRIS, "bold")
            label(im, 952, y + 52, task, 30, WRITING)
        label(im, 951, 859, "单场景仿真   /   旁白与语音样本均为离线合成", 25, SILVER)


def chapters(plan):
    lines = [
        ";FFMETADATA1",
        "title=Skydive StreamRUA · 机械臂如何接住一句改口",
        "artist=Skydive StreamRUA",
    ]
    for r in plan["chapters"]:
        lines.extend(
            [
                "[CHAPTER]",
                "TIMEBASE=1/1000",
                "START=" + str(r["start"]),
                "END=" + str(r["end"]),
                "title=" + r["zh"],
            ]
        )
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument(
        "clips",
        nargs="*",
        type=Path,
        help="Fresh narration folders. Omit to copy the bundled AAC track and its verified clock.",
    )
    a = ap.parse_args()
    out = a.out
    out.mkdir(parents=True, exist_ok=False)
    original = None
    if a.clips:
        clips = read_clips(a.clips)
    else:
        original = load(DATA / "inside.json")
        audit(original)
        clips = original["clips"]
    plan = schedule(clips)
    d = Director(plan)
    times = timestamps(plan, d.traces)
    print(len(times), plan["duration_ms"], flush=True)
    plan.update(
        clips={
            k: {a: b for a, b in c.items() if a not in ("source", "zh", "en")}
            for k, c in clips.items()
        },
        bindings=bindings(),
        events=d.signals,
        lanes=d.timeline_data,
        frames=len(times),
        size=[W, H],
    )
    if original:
        soundtrack = MEDIA / "inside.mp4"
        encoder = ["-c:a", "copy"]
    else:
        soundtrack = out / "voice.wav"
        assemble(clips, plan, soundtrack)
        encoder = ["-c:a", "aac", "-b:a", "112k", "-ar", "48000"]
    for lang in ("en", "zh"):
        (out / f"inside.{lang}.vtt").write_text(captions(plan, lang), encoding="utf8")
    (out / "chapter.ffmeta").write_text(chapters(plan), encoding="utf8")
    (out / "notes.json").write_text(
        json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf8"
    )
    cover = d.frame(8400)
    cover.resize((1280, 720), Image.Resampling.LANCZOS).save(
        out / "inside.webp", quality=93, method=5
    )
    plan["stills"] = {}
    still_frames = {t: (name, cue) for name, cue, t in stills(plan, times)}
    video = Movie(out / "image.mp4")
    try:
        name = None
        for j, t in enumerate(times):
            im = d.frame(t)
            if t in still_frames:
                filename, key = still_frames[t]
                im.save(out / filename, quality=94, method=5)
                plan["stills"][filename] = dict(
                    pts_ms=t, key=key, sha256=sha(out / filename)
                )
            if d.key != name or j % 300 == 0:
                print(j, timecode(t), d.key, d.cue_id, flush=True)
                name = d.key
            video.put(im, t)
    finally:
        video.close()
    movie = out / "inside.mp4"
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-loglevel",
            "error",
            "-i",
            str(out / "image.mp4"),
            "-i",
            str(soundtrack),
            "-i",
            str(out / "chapter.ffmeta"),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-map_metadata",
            "2",
            "-map_chapters",
            "2",
            "-c:v",
            "copy",
            *encoder,
            "-metadata:s:a:0",
            "language=zho",
            "-movflags",
            "+faststart",
            str(movie),
        ],
        check=True,
    )
    with av.open(str(movie)) as f:
        pts = [u.pts * u.time_base * 1000 for u in f.decode(video=0)]
        require(pts == times, "Timestamps changed during encoding")
    plan.update(sha256=sha(movie), pcm=original["pcm"] if original else sha(soundtrack))
    (out / "inside.json").write_text(
        json.dumps(plan, indent=2, ensure_ascii=False) + "\n", encoding="utf8"
    )
    print("OK", movie.stat().st_size, plan["sha256"], flush=True)


if __name__ == "__main__":
    main()
