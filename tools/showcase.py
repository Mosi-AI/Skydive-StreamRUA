"""Render a bilingual, real-time film from two episodes and one matched comparison.

Video frames come exclusively from the lossless MuJoCo recordings. The comparison
uses a union of presentation times, aligned on server receipt of the same revision.
"""

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
from bisect import bisect_right
from functools import lru_cache
from pathlib import Path

import av
import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from report import MODES, prefix_key
from streamrua.audit import FIRST, evaluate, held, records
from streamrua.physics import CARTONS, JUICE, MILK, NAMES, SETTLE
from streamrua.evidence import Movie, save
from streamrua.replay import arm_streams, require, verify

BG = "#f9f8f5"
PANEL = "#203734"
INK = "#232422"
DIM = "#555953"
LINE = "#d8d8d1"
RED = "#b63f26"
MINT = "#23625d"
AMBER = "#955022"
JADE = "#deebe7"
CHALK = "#fff9ed"
BRIGHT = "#ff996d"
MIST = "#abcfc4"
FILM = (1280, 720)
GRID = (1440, 1080)
WINDOW = (-1450, 5250)
PHASES = {
    "approach": ("接近", "Approach"),
    "descend": ("下探", "Descent"),
    "grip": ("抓取", "Grasp"),
    "lift": ("抬起", "Lift"),
    "clear": ("避让", "Clearance"),
    "lower": ("放下", "Placement"),
    "release": ("松爪", "Release"),
    "retreat": ("撤离", "Retreat"),
}


@lru_cache(maxsize=160)
def font(size, face="normal"):
    if face in ("normal", "bold"):
        # Use the same variable font as the local project page.
        f = ImageFont.truetype(str(ROOT / "docs/fonts/DM-Sans.ttf"), size)
        f.set_variation_by_axes([min(40, max(9, size)), 730 if face == "bold" else 490])
        return f
    path = {
        "mono": "DejaVuSansMono.ttf",
        "code": "DejaVuSansMono-Bold.ttf",
        "zh": os.environ["STREAMRUA_FONT"],
    }[face]
    return ImageFont.truetype(path, size)


def label(draw, x, y, text, size=17, fill=INK, face="normal", right=False, width=None):
    f = font(size, face)
    if width is not None:
        while f.getlength(text) > width and size > 11:
            size -= 1
            f = font(size, face)
        require(f.getlength(text) <= width, "Caption overflow")
    draw.text((x, y), text, fill, font=f, anchor="rm" if right else "lm")


@lru_cache(maxsize=2)
def arm_mark(size):
    # Supersample the geometry of docs/mark.svg for small video headers.
    icon = Image.new("RGBA", (160, 160))
    d = ImageDraw.Draw(icon)
    d.rounded_rectangle((0, 0, 159, 159), 32, fill=RED)
    for path in [
        [(8, 31), (21, 31)],
        [(14, 30), (10, 18), (24, 9), (30, 19)],
        [(25, 26), (26, 20), (33, 19), (35, 24)],
    ]:
        d.line([(4 * x, 4 * y) for x, y in path], fill=CHALK, width=13, joint="curve")
        for x, y in (path[0], path[-1]):
            d.ellipse((4 * x - 6, 4 * y - 6, 4 * x + 6, 4 * y + 6), fill=CHALK)
    for x, y, r in [(40, 72, 21), (96, 38, 18)]:
        d.ellipse((x - r, y - r, x + r, y + r), fill=RED, outline=CHALK, width=12)
    return icon.resize((size, size), Image.Resampling.LANCZOS)


def logo(canvas, x, y, size=36):
    icon = arm_mark(size)
    canvas.paste(icon, (x, y), icon)
    label(
        ImageDraw.Draw(canvas),
        x + size + 11,
        y + size // 2,
        "Skydive StreamRUA",
        26 if size == 36 else 29,
        face="bold",
    )


def frame_box(canvas, img, x, y, w, h, radius=14):
    tile = img.resize((w, h), Image.Resampling.LANCZOS)
    mask = Image.new("L", (w, h))
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, w - 1, h - 1), radius, fill=255)
    canvas.paste(tile, (x, y), mask)


def header(canvas, code, title, zh):
    draw = ImageDraw.Draw(canvas)
    logo(canvas, 32, 19)
    draw.line((344, 23, 344, 51), LINE, 2)
    label(draw, 364, 37, code, 17, RED, "code")
    label(draw, 474, 37, title, 22, INK, "bold", width=260)
    label(draw, 751, 36, zh, 21, DIM, "zh", width=212)
    label(draw, 1168, 37, "LIBERO  /  MuJoCo", 17, DIM, "mono", True)
    draw.rounded_rectangle((1185, 20, 1248, 54), 6, fill=JADE)
    label(draw, 1203, 37, "1×", 19, MINT, "bold")
    return draw


def seconds(ms):
    return f"{ms // 60000:02}:{(ms // 1000) % 60:02}.{ms % 1000:03}"


def motion_strip(draw, rows, i, left, top, width, height):
    data = rows[max(FIRST, i - 58) : i + 1]
    draw.line((left, top + height, left + width, top + height), LINE, 1)
    points = []
    for j, r in enumerate(data):
        x = left + width - (len(data) - j - 1) * width / 58
        speed = math.hypot(*r["velocity"])
        y = top + height - height * min(1, speed / 0.275)
        points.append((x, y))
    if len(points) > 1:
        draw.line(points, MINT, width=3, joint="curve")
    x, y = points[-1]
    draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=MINT)


class ControlTrack:
    """Only committed calls appear in a film. Received program tails stay hidden."""

    def __init__(self, policy, rows, events):
        require(policy in ("arm", "tools"), "Unknown recording policy")
        self.policy = policy
        self.records = []
        self.steps = []
        streams = arm_streams(events)
        require(
            policy == "arm" or not streams, "Tool recording contains generated calls"
        )
        handoffs = {e["step"] + 1: e for e in events if e["event"] == "handover"}
        start = rows[FIRST]["begin_ns"]
        owner = source = seq = tool = None
        previous = None
        for step, row in enumerate(rows[FIRST:], FIRST):
            require(row["step"] == step, "Misaligned frame and control step")
            if h := handoffs.get(step):
                owner = h["version"]
                tool = h["intent"]["tool"]
                require(h["at_ns"] <= row["begin_ns"], "Premature handover")
                # A pause has no model call. Resume explicitly continues the
                # program the gripper was following when the operator paused.
                if tool not in ("pause", "ask", "resume"):
                    source, seq = owner, h["seq"]
            require(
                owner == row["version"], "Frame does not belong to its displayed owner"
            )
            ref = row.get("arm")
            line = None
            if row["phase"] in ("paused", "clarifying"):
                require(ref is None, "No arm calls allowed while paused")
                kind = "hold"
                text = "PAUSE" if row["phase"] == "paused" else "ASK"
            elif policy == "arm":
                require(
                    ref and ref["seq"] == seq and seq in streams, "Wrong arm stream"
                )
                lines = streams[seq].lines
                require(0 <= ref["index"] < len(lines), "Invalid arm line")
                line = lines[ref["index"]]
                require(
                    line["version"] == source and line["call"] == ref["call"],
                    "Generated call does not match the control step",
                )
                require(line["at_ns"] <= row["begin_ns"], "Unreceived arm call")
                op = line["call"]["op"]
                if op == "goto":
                    require(
                        row["phase"] not in ("grip", "release")
                        and [v / 1000 for v in line["call"]["xyz_mm"]]
                        == row["waypoint"],
                        "Displayed target differs from the generated waypoint",
                    )
                else:
                    require(
                        (op, row["phase"], row["grip"])
                        in (("close", "grip", 1), ("open", "release", -1)),
                        "Unexpected gripper instruction",
                    )
                kind, text = "arm", line["text"]
            else:
                require(ref is None, "A tool recording cannot display Cartesian calls")
                kind, text = "tool", tool
            key = (owner, kind, text, ref)
            if key == previous:
                continue
            previous = key
            rec = dict(
                step=step,
                version=owner,
                kind=kind,
                text=text,
                start_ms=round((row["begin_ns"] - start) / 1e6, 3),
            )
            if line:
                rec.update(
                    source_version=source,
                    seq=seq,
                    index=line["index"],
                    decoded_ms=round((line["decoded_ns"] - start) / 1e6, 3),
                    received_ms=round((line["at_ns"] - start) / 1e6, 3),
                )
            self.records.append(rec)
            self.steps.append(step)

    def at(self, step):
        i = bisect_right(self.steps, step)
        require(i > 0, "No motion before the first control step")
        return self.records[i - 1]

    def recent(self, step, count=3):
        end = bisect_right(self.steps, step)
        return self.records[max(0, end - count) : end]


def instruction_note(call):
    if call["kind"] == "hold":
        return (
            ("位置保持", "Hold position")
            if call["text"] == "PAUSE"
            else ("等待选择", "Awaiting a choice")
        )
    if call["kind"] == "tool":
        return "工具选择", "Tool selection"
    return {
        "G": ("目标坐标", "X  Y  Z   /   mm"),
        "C": ("闭合夹爪", "Close gripper"),
        "O": ("打开夹爪", "Open gripper"),
    }[call["text"][0]]


def action_panel(canvas, x, y, w, row, track, *, answer=None, crops=None):
    """A dark instrument panel contrasts with the paper and raw camera feed."""
    draw = ImageDraw.Draw(canvas)
    call = track.at(row["step"])
    detailed = w >= 500
    owner = call["version"]
    end = x + w
    h = 206 if detailed else 184
    draw.rounded_rectangle((x, y, end, y + h), 11, fill=PANEL)
    draw.ellipse((x + 21, y + 23, x + 31, y + 33), fill=BRIGHT)
    channel = {"arm": "ARM", "tool": "TOOL", "hold": "HOLD"}[call["kind"]]
    title = "CONTROLLER" if channel == "HOLD" else "Fast-RUA-4B-SFT"
    label(draw, x + 42, y + 28, f"{title}    /    {channel}", 17, CHALK, "bold")
    label(draw, end - 21, y + 28, f"执行   v{owner}", 19, CHALK, "zh", True)
    limit = w - (221 if detailed else 42)
    text = call["text"]
    label(
        draw,
        x + 20,
        y + (78 if detailed else 73),
        text,
        32 if detailed else 34,
        BRIGHT,
        "code",
        width=limit,
    )
    zh, en = instruction_note(call)
    baseline = y + (124 if detailed else 113)
    label(draw, x + 21, baseline, zh, 19, CHALK, "zh", width=132)
    pos = x + 35 + font(19, "zh").getlength(zh)
    label(draw, pos, baseline + 1, en, 17, MIST, "bold", width=limit - (pos - x - 21))
    if detailed:
        if answer:
            label(
                draw,
                end - 140,
                y + 28,
                f"INPUT #{answer['input_step']:03}",
                14,
                MIST,
                "mono",
                True,
            )
            for n, crop in enumerate(crops, 1):
                left = end - 186 + (n - 1) * 90
                selected = answer["selected"] == str(n)
                edge = BRIGHT if selected else "#53736a"
                draw.rounded_rectangle(
                    (left - 3, y + 42, left + crop.width + 2, y + 47 + crop.height),
                    6,
                    fill=edge,
                )
                canvas.paste(crop, (left, y + 45))
                draw.rounded_rectangle(
                    (left + 4, y + 51, left + 25, y + 73),
                    4,
                    fill=BRIGHT if selected else PANEL,
                )
                label(
                    draw,
                    left + 10,
                    y + 62,
                    str(n),
                    16,
                    PANEL if selected else CHALK,
                    "bold",
                )
        else:
            for left in (end - 124, end - 98):
                draw.rounded_rectangle(
                    (left, y + 76, left + 12, y + 126), 3, fill=BRIGHT
                )
    rule = y + h - 47
    draw.line((x + 21, rule, end - 21, rule), "#45605a", 1)
    phase = row["phase"]
    target = row["target"]
    item = "Milk" if target == MILK else "Juice"
    if phase == "paused":
        if target and held(row, target):
            cn = "夹持" + NAMES[target]
            desc = "Holding " + item.lower()
        else:
            cn, desc = "暂停中", "Paused"
    elif phase == "clarifying":
        cn, desc = "询问中", "Asking for clarification"
    elif phase == "carry":
        home = row["destination"] == "origin"
        cn = NAMES[target] + (" → 原位" if home else " → 篮子")
        desc = item + (" to origin" if home else " to basket")
    else:
        action, phase_name = PHASES[phase]
        cn = f"{action} · {NAMES[target]}"
        desc = f"{phase_name} · {item}"
    label(draw, x + 21, rule + 24, cn, 19, CHALK, "zh")
    where = x + 37 + font(19, "zh").getlength(cn)
    if call["kind"] == "arm":
        original = call["source_version"]
        note = (
            "FROM " if original != owner else ""
        ) + f"v{original}  L{call['index'] + 1:02}"
    elif call["kind"] == "hold":
        note = "HOLD"
    else:
        note = "TOOL"
    label(
        draw,
        where,
        rule + 25,
        desc,
        18,
        MIST,
        width=end - where - 42 - font(16, "mono").getlength(note),
    )
    label(draw, end - 21, rule + 25, note, 16, MIST, "mono", True)


def camera(canvas, image, x, y, w, h, rows, i, zh, en, accent=RED):
    """Keep the hand and both cartons visible above the caption strip."""
    frame_box(canvas, image, x, y, w, h, 12)
    d = ImageDraw.Draw(canvas)
    layer = ImageDraw.Draw(canvas, "RGBA")
    plate = (255, 254, 249, 238)
    large = w > 800
    left, right = x + 18, x + w - 18
    top = y + 18
    layer.rounded_rectangle((left, top, left + 124, top + 36), 6, fill=plate)
    label(d, left + 14, top + 18, f"STEP {i:03}", 17, INK, "code")
    grip = next((o for o in CARTONS if held(rows[i], o)), None)
    if grip:
        height = round(
            1000
            * (
                rows[i]["objects"][grip]["pos"][2]
                - rows[SETTLE]["objects"][grip]["pos"][2]
            )
        )
        layer.rounded_rectangle((right - 244, top, right, top + 36), 6, fill=plate)
        label(d, right - 231, top + 17, "双指夹持", 17, MINT, "zh")
        label(d, right - 153, top + 18, "GRIP", 15, MINT, "bold")
        label(d, right - 12, top + 18, f"{height:+d} mm", 16, INK, "code", True)
    base = y + h - 18
    top = base - (108 if large else 93)
    layer.rounded_rectangle((left, top, right, base), 8, fill=plate)
    d.rounded_rectangle((left + 17, top + 17, left + 21, base - 17), 2, fill=accent)
    label(
        d,
        left + 39,
        top + (34 if large else 29),
        zh,
        30 if large else 24,
        INK,
        "zh",
        width=w - 100,
    )
    label(
        d,
        left + 39,
        base - (31 if large else 26),
        en,
        23 if large else 19,
        DIM,
        width=w - 100,
    )


class Clip:
    def __init__(self, folder, case):
        self.path = folder
        self.summary = evaluate(folder)
        require(
            self.summary["case"] == case and self.summary["case_pass"],
            "Select a successful run",
        )
        self.name = folder.name
        self.events = records(folder / "events.jsonl")
        self.rows = records(folder / "steps.jsonl")
        self.policy = json.loads((folder / "metadata.json").read_text()).get(
            "policy", "tools"
        )
        self.controls = ControlTrack(self.policy, self.rows, self.events)
        self.start = self.rows[FIRST]["begin_ns"]
        self.duration = round((self.rows[-1]["end_ns"] - self.start) / 1e6)
        self.change = self.summary["changes"][1]
        self.command = self.change["received_ns"]
        self.pts = [round((r["begin_ns"] - self.command) / 1e6) for r in self.rows]
        self.voice = next(
            (e["at_ns"] for e in self.events if e["event"] == "voice_start"), None
        )
        self.text = [
            e
            for e in self.events
            if e["event"] in {"command", "voice_partial", "voice_final"}
        ]

    def source(self):
        with av.open(str(self.path / "frames.mkv")) as src:
            for i, frame in enumerate(src.decode(video=0)):
                if i >= FIRST:
                    yield i, frame.to_image().convert("RGB")

    def tiles(self):
        for i, image in self.source():
            if self.pts[i] > WINDOW[1]:
                break
            yield self.pts[i], i, image

    def scene(self, image, i, voice):
        row = self.rows[i]
        now = row["begin_ns"]
        ms = round((now - self.start) / 1e6)
        changed = row["requested"] >= 2
        recording = voice and self.voice <= now < self.command
        pending = row["requested"] != row["version"]
        frame = Image.new("RGB", FILM, BG)
        if voice:
            d = header(frame, "01 · D07", "Spoken correction", "语音改口")
        else:
            d = header(
                frame, "02 · " + self.summary["case"], "Mid-grasp change", "持物换单"
            )
        x = 834
        request = next(
            e
            for e in reversed(self.text)
            if e["event"] == "command" and e["at_ns"] <= now
        )
        if recording:
            partial = next(
                (
                    e["text"]
                    for e in reversed(self.text)
                    if e["event"] == "voice_partial" and e["at_ns"] <= now
                ),
                "",
            )
            cn = (partial or "正在聆听") + "…"
            en = "Synthetic Mandarin · transcript in progress"
            source = "ASR PARTIAL"
        else:
            cn = request["text"]
            en = (
                "Put the orange juice in the basket."
                if not changed
                else "No, put the milk in the basket."
                if voice
                else "Return the juice. Put the milk in the basket."
            )
            source = (
                "ASR FINAL" if voice and changed else "TEXT"
            ) + f"  /  v{row['requested']}"
        label(d, x, 95, "合成语音" if recording else "最新请求", 18, RED, "zh")
        label(d, x + 85, 96, "SPEECH" if recording else "REQUEST", 15, RED, "bold")
        label(d, 1248, 96, source, 16, RED, "code", True)
        label(d, x, 143, cn, 25, INK, "zh", width=414)
        label(d, x, 183, en, 19, DIM, width=414)
        action_panel(frame, x, 216, 414, row, self.controls)

        # History shows only the calls already submitted to the controller.
        label(d, x, 432, "已执行", 17, DIM, "zh")
        label(d, x + 67, 433, "CONTROL HISTORY", 14, DIM, "bold")
        label(d, 1248, 433, "首步  /  STEP", 16, DIM, "zh", True)
        d.line((x, 452, 1248, 452), LINE, 1)
        history = self.controls.recent(i)
        for n, call in enumerate(history):
            y = 473 + 31 * n
            color = MINT if n == len(history) - 1 else DIM
            label(d, x, y, f"v{call['version']}", 16, color, "code")
            label(d, x + 49, y, call["text"], 17, color, "mono", width=255)
            if call["text"] in ("C", "O"):
                zh, en_action = instruction_note(call)
                label(d, x + 75, y, zh, 16, color, "zh")
                label(d, x + 151, y, en_action, 16, color)
            label(d, 1248, y, f"#{call['step']:03d}", 16, color, "mono", True)
        d.line((x, 558, 1248, 558), LINE, 1)
        label(d, x, 581, "末端速度", 18, DIM, "zh")
        label(d, x + 86, 582, "TIP SPEED", 15, DIM, "bold")
        label(
            d,
            1248,
            582,
            f"{math.hypot(*row['velocity']) * 1000:.1f} mm/s",
            19,
            MINT,
            "code",
            True,
        )
        motion_strip(d, self.rows, i, x + 3, 604, 406, 45)

        if pending:
            zh = "v2 尚未接管，v1 继续沿可逆轨迹运动。"
            en = "v2 is pending. The arm keeps moving under v1."
        elif recording:
            zh = "语音转写中，机械臂继续接近橙汁。"
            en = "The arm keeps reaching for the juice until the transcript is final."
        elif row["target"] == JUICE:
            if changed:
                zh = "先放回橙汁，再去拿牛奶。"
                en = "Return the juice before picking up the milk."
            elif held(row, JUICE):
                zh = "双指夹住橙汁，保持抓握。"
                en = "Both gripper pads are in contact with the juice carton."
            else:
                zh = "第一条指令，拿橙汁。"
                en = "The first request sends the arm towards the juice."
        elif row["phase"] in ("release", "retreat"):
            zh = "篮子托住牛奶，夹爪松开。"
            en = "The basket supports the milk as the gripper opens."
        elif held(row, MILK):
            zh = "双指夹持牛奶，送往篮子。"
            en = "Both pads grip the milk for delivery."
        elif voice:
            zh = "语音定稿已生效，转向牛奶。"
            en = "The final transcript asks for milk. The arm turns towards it."
        else:
            zh = "橙汁归位，接着拿牛奶。"
            en = "The juice is back on the table. Now reach for the milk."
        camera(frame, image, 32, 78, 768, 576, self.rows, i, zh, en)
        label(d, 32, 687, self.name, 15, DIM, "mono", width=560)
        label(d, 800, 687, seconds(ms), 17, INK, "code", True)
        label(d, x, 686, "真值辅助 · OSC 执行", 17, MINT, "zh")
        label(
            d, 1248, 687, "Ground truth  /  OSC_POSE", 17, MINT, "bold", True, width=232
        )
        return ms, frame

    def chapter(self, video, offset, poster=None):
        voice = self.voice is not None
        count = 0
        for i, source in self.source():
            ms, frame = self.scene(source, i, voice)
            if poster is not None and i == self.change["step"] + 1:
                frame.save(poster)
            video.push(frame, (offset + ms) * 1_000_000)
            count += 1
        return dict(
            run=self.name,
            policy=self.policy,
            commands=self.controls.records,
            first=FIRST,
            last=self.rows[-1]["step"],
            start_ms=offset,
            end_ms=offset + self.duration,
            frames=count,
        )


def align(clips):
    # Each view retains its most recent real image until the next recorded step.
    # In serial-1 this exposes the actual wait with no manufactured motion.
    points = sorted(
        {WINDOW[0]}
        | {ms for c in clips for ms in c.pts[FIRST:] if WINDOW[0] < ms < WINDOW[1]}
    )
    streams = [c.tiles() for c in clips]
    waiting = [next(it) for it in streams]
    active = [None] * len(clips)
    for t in points:
        for i, it in enumerate(streams):
            while waiting[i] and waiting[i][0] <= t:
                active[i] = waiting[i][1:]
                waiting[i] = next(it, None)
        require(all(active), "Comparison must start during both approaches")
        yield t, tuple(active)


def compare(canvas, clips, t, active, four):
    d = ImageDraw.Draw(canvas)
    right = canvas.width - 36
    logo(canvas, 36, 18)
    label(d, 358, 36, "D10" if four else "03 · D10", 17, RED, "code")
    label(d, 461, 35, "同指令对照", 20, INK, "zh")
    label(d, 577, 36, "Matched revision", 21, INK, "bold")
    label(
        d,
        right - 193,
        35,
        "改拿牛奶   /   Milk" if t >= 0 else "拿橙汁   /   Juice",
        18,
        MINT if t >= 0 else DIM,
        "zh",
        True,
    )
    label(d, right, 36, f"1×   {t / 1000:+.3f} s", 19, RED, "code", True)
    d.line((36, 70, right, 70), LINE, 1)
    for j, (clip, (i, img)) in enumerate(zip(clips, active, strict=True)):
        if four:
            x = 40 + (j % 2) * 701
            y = 97 + (j // 2) * 472
            w, h = 504, 378
        else:
            x, y = 32 + j * 620, 98
            w, h = 596, 447
        mode = clip.summary["mode"]
        row = clip.rows[i]
        result = clip.change
        tone = RED if mode == "serial-1" else MINT if mode == "stream-4" else INK
        label(d, x, y, mode, 23, tone, "bold")
        elapsed = seconds(round((row["begin_ns"] - clip.start) / 1e6))
        label(d, x + w, y, f"STEP {i:03}   /   {elapsed}", 16, DIM, "mono", True)
        frame_box(canvas, img, x, y + 23, w, h, 9)
        # The displayed version and call belong to this actual image. A serial
        # gap keeps the prior frame visible even when the comparison clock moves.
        call = clip.controls.at(i)
        note = "XYZ mm" if call["text"].startswith("G ") else instruction_note(call)[1]
        strip = y + h + 30
        d.rounded_rectangle((x, strip, x + w, strip + 39), 6, fill=PANEL)
        label(d, x + 16, strip + 20, f"v{call['version']}", 17, CHALK, "code")
        label(d, x + 72, strip + 20, call["text"], 19, BRIGHT, "code", width=w - 245)
        label(d, x + w - 15, strip + 20, note, 16, MIST, "bold", True, width=147)
        waiting = 0 <= t < result["returned_ms"]
        dt = "—" if t < 0 else f"{min(t, result['returned_ms']):.0f} ms"
        turn = "—" if t < result["turn_ms"] else f"{result['turn_ms']:.1f} ms"
        dt_label = "等待中" if waiting else "结果返回"
        if four:
            u = x + w + 20
            d.line((u, y + 135, u + 127, y + 135), LINE, 1)
            d.line((u, y + 278, u + 127, y + 278), LINE, 1)
            label(d, u, y + 82, "当前版本", 16, DIM, "zh")
            label(d, u, y + 111, f"v{row['version']}", 22, tone, "code")
            label(d, u, y + 175, dt_label, 17, DIM, "zh")
            label(d, u, y + 201, "PENDING" if waiting else "ACTION", 15, DIM, "bold")
            label(d, u, y + 238, dt, 19, RED if waiting else INK, "code", width=130)
            label(d, u, y + 319, "实测转向", 17, DIM, "zh")
            label(d, u, y + 345, "TURN", 15, DIM, "bold")
            label(d, u, y + 382, turn, 19, MINT, "code", width=130)
        else:
            label(d, x, 646, dt_label, 17, DIM, "zh")
            label(d, x + 78, 647, "Pending" if waiting else "Action", 17, DIM)
            label(d, x + 165, 647, dt, 18, RED if waiting else INK, "code")
            label(d, x + 315, 646, "实测转向", 17, DIM, "zh")
            label(d, x + 397, 647, "Turn", 17, DIM)
            label(d, x + w, 647, turn, 18, MINT, "code", True)
    footer = canvas.height - 24
    record = f"{clips[0].path.parent.name}  /  trial {clips[0].summary['trial']:02}"
    label(d, 36, footer, record, 15, DIM, "mono", width=535)
    label(d, right - 497, footer, "收件对齐  /  receipt = 0", 16, DIM, "zh", True)
    label(d, right - 463, footer, "真值辅助 · OSC 执行", 16, MINT, "zh")
    label(
        d,
        right,
        footer,
        "Fast-RUA 4B   /   Ground truth + OSC_POSE",
        16,
        MINT,
        "bold",
        True,
        width=305,
    )


def comparison(movie, clips, offset, four):
    require(len({c.policy for c in clips}) == 1, "Cannot mix control policies in D10")
    indices = []
    for t, active in align(clips):
        frame = Image.new("RGB", GRID if four else FILM, BG)
        compare(frame, clips, t, active, four)
        movie.push(frame, (offset + t - WINDOW[0]) * 1_000_000)
        indices.append([t, *[i for i, _ in active]])
    return dict(
        runs=[c.name for c in clips],
        policy=clips[0].policy,
        commands=[c.controls.records for c in clips],
        alignment_ms=list(WINDOW),
        start_ms=offset,
        end_ms=offset + WINDOW[1] - WINDOW[0],
        frames=len(indices),
        samples=indices,
    )


def audio(file, dest, clip):
    wav = ROOT / "assets/zh-correction-01.wav"
    begin = next(x for x in clip.events if x["event"] == "voice_start")
    require(
        hashlib.sha256(wav.read_bytes()).hexdigest()
        == "3261808925c5c50cfa468705ce1880824f34c352def6fd5180cee11993fd5689",
        "Fixture mismatch",
    )
    samples = round((begin["at_ns"] - clip.start) * 16000 / 1e9)
    with av.open(str(file)) as container:
        track = container.streams.video[0]
        length = round(track.duration * track.time_base * 16000)
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-nostdin",
            "-v",
            "error",
            "-n",
            "-i",
            str(file),
            "-i",
            str(wav),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-af",
            f"adelay={samples}S,apad=whole_len={length}",
            "-movflags",
            "+faststart",
            str(dest),
        ],
        check=True,
        timeout=60,
    )
    return samples


def check_movie(path, wanted):
    with av.open(str(path)) as src:
        media = list(round(f.time * 1000, 4) for f in src.decode(video=0))
    require(len(media) == len(wanted), "Frame count mismatch")
    diff = max(abs(a - b) for a, b in zip(media, wanted, strict=True))
    require(diff < 0.01, "Presentation timestamps changed")
    return dict(
        frames=len(media),
        last_pts_ms=media[-1],
        max_pts_drift_ms=diff,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )


def film_captions(folder, speech, swap, comparison, trial):
    """Time scene descriptions to actual events and the aligned comparison window."""

    def ms(clip, stamp):
        return round((stamp - clip.start) / 1e6)

    def phase(clip, name, target):
        return ms(
            clip,
            next(
                r["begin_ns"]
                for r in clip.rows[FIRST:]
                if r["phase"] == name and r["target"] == target
            ),
        )

    def fmt(t):
        seconds, ms_part = divmod(t, 1000)
        minutes, sec = divmod(seconds, 60)
        hours, minute = divmod(minutes, 60)
        return f"{hours:02}:{minute:02}:{sec:02}.{ms_part:03}"

    origin = speech.duration
    compare_at = comparison["start_ms"]
    receipt = compare_at - comparison["alignment_ms"][0]
    speech_end = next(e["at_ns"] for e in speech.events if e["event"] == "voice_end")
    cues = [
        (
            0,
            "[Typed request] Put the orange juice in the basket.",
            "【文字】把橙汁放进篮子里。",
        ),
        (
            ms(speech, speech.voice),
            "[Synthetic Mandarin] Orange juice… no, put the milk in the basket.",
            "【合成普通话】还是橙汁，不对，改拿牛奶放进篮子。",
        ),
        (
            ms(speech, speech.command),
            "The final transcript reaches Fast-RUA. The arm turns toward milk.",
            "本地语音定稿后，Fast-RUA 收到改口。机械臂转向牛奶。",
        ),
        (
            phase(speech, "grip", MILK),
            "The fingers close around the milk carton and lift it.",
            "夹爪合拢，抓起牛奶。",
        ),
        (
            phase(speech, "lower", MILK),
            "The arm lowers the milk into the basket, opens and withdraws.",
            "牛奶落到篮内，夹爪松开并撤离。",
        ),
        (
            origin,
            "[New episode] Put the orange juice in the basket.",
            "【新回合】把橙汁放进篮子里。",
        ),
        (
            origin + phase(swap, "grip", JUICE),
            "The gripper picks up the juice.",
            "夹爪抓起橙汁。",
        ),
        (
            origin + ms(swap, swap.command),
            "[Typed revision] Put the juice back. Bring the milk instead.",
            "【文字改口】把橙汁放回原处，改把牛奶放进篮子。",
        ),
        (
            origin + phase(swap, "release", JUICE),
            "The table supports the juice before the fingers open.",
            "橙汁落到桌面后，夹爪才松开。",
        ),
        (
            origin + phase(swap, "grip", MILK),
            "The same arm picks up the milk.",
            "同一只机械臂接着抓起牛奶。",
        ),
        (
            origin + phase(swap, "lower", MILK),
            "The milk reaches the basket. The fingers open.",
            "牛奶落入篮中，夹爪松开。",
        ),
        (
            compare_at,
            "[Two runs] Both arms reach for juice.",
            "【两个独立回合】两边都在接近橙汁。",
        ),
        (
            receipt,
            "[Revision] Get the milk. The left arm waits. The right arm keeps moving.",
            "【改口】换成牛奶。左边等待推理，右边继续运动。",
        ),
        (
            receipt + 2250,
            f"Trial {trial:02} shows the measured time to the first action and the physical turn.",
            f"画面给出第 {trial:02} 组实测的首条动作返回和实际转向时间。",
        ),
    ]
    for index, locale in enumerate(["en", "zh"], 1):
        lines = ["WEBVTT", ""]
        for i, cue in enumerate(cues):
            finish = cues[i + 1][0] if i + 1 < len(cues) else comparison["end_ms"]
            if i == 1:
                finish = min(ms(speech, speech_end), finish)
            require(cue[0] < finish, "Caption times out of order")
            lines.extend([f"{fmt(cue[0])} --> {fmt(finish)}", cue[index], ""])
        with (folder / f"film.{locale}.vtt").open("x", encoding="utf8") as track:
            track.write("\n".join(lines) + "\n")


def build(voice, swap, benchmark, output, trial):
    out = output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    a = Clip(voice, "D07")
    b = Clip(swap, "D05")
    group = [Clip(benchmark / f"{trial:02}-D10-{m}", "D10") for m in MODES]
    for c in [a, b, *group]:
        print("Checking", c.name, flush=True)
        verify(c.path)
    require(
        len({prefix_key(c.path, c.summary) for c in group}) == 1, "Inputs do not match"
    )
    a_times = [round((r["begin_ns"] - a.start) / 1e6) for r in a.rows[FIRST:]]
    b_times = [
        a.duration + round((r["begin_ns"] - b.start) / 1e6) for r in b.rows[FIRST:]
    ]
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        track = Path(tmp) / "camera.mp4"
        video = Movie(track, size=FILM)
        try:
            one = a.chapter(video, 0)
            two = b.chapter(video, a.duration, poster=out / "cover.png")
            three = comparison(
                video, [group[0], group[-1]], a.duration + b.duration, False
            )
        finally:
            video.close()
        offset = audio(track, out / "streamrua.mp4", a)
        audio(a.path / "realtime.mp4", out / "D07.mp4", a)
    tiles = Movie(out / "D10.mp4", size=GRID)
    try:
        grid = comparison(tiles, group, 0, True)
    finally:
        tiles.close()
    checks = {}
    checks["D07"] = check_movie(out / "D07.mp4", a_times)
    checks["D10"] = check_movie(
        out / "D10.mp4", [v[0] - WINDOW[0] for v in grid["samples"]]
    )
    target = (
        a_times
        + b_times
        + [a.duration + b.duration + v[0] - WINDOW[0] for v in three["samples"]]
    )
    checks["film"] = check_movie(out / "streamrua.mp4", target)
    film_captions(out, a, b, three, trial)
    save(
        out / "film.json",
        dict(
            chapters=[one, two, three],
            grid=grid,
            trial=trial,
            comparison=benchmark.name,
            offset_samples_16k=offset,
            checks=checks,
        ),
    )
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("voice", "swap", "benchmark", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--trial", type=int, default=1)
    build(**vars(p.parse_args()))
