"""Render an audited voice episode, using the camera-stream split screen.

The host clock starts with the first PCM recording. Each camera state is shown
at least once. Guided mode shortens quiet gaps, never edits the PCM or the
order of physical states. Extra frames update only the live instrumentation.
"""

from __future__ import annotations

import argparse
import bisect
import itertools
import json
import math
import subprocess
import tempfile
from pathlib import Path

import av
import imageio_ffmpeg
import numpy as np
from PIL import Image

from streamrua.actions.audit import verify_episode
from streamrua.actions.speech import CLIPS, read_pcm
from streamrua.bench.audit import read, require, rows
from streamrua.bench.recorder import hashfile
from tools.inside.render import Movie, bar, disk, label

INK, DARK, SOFT = "#132d37", "#102c35", "#506774"
PAPER, MIST, RULE = "#ffffff", "#f3f6f6", "#dde6e8"
WARN, WAIT = "#994215", "#fff2d9"
VERSIONS = {
    0: (SOFT, "#ecf1f3"),
    1: ("#344a68", "#e1eaf4"),
    2: ("#264da2", "#e7efff"),
    3: ("#995217", "#fff1db"),
    4: ("#006859", "#def4ef"),
}
NAMES = {"libero": "LIBERO", "robotwin": "RoboTwin 2.0", "robodojo": "RoboDojo"}
CAPTIONS = {
    "juice": ("Put the orange juice in the basket.", "橙汁", "Juice"),
    "milk": ("Switch to milk.", "牛奶", "Milk"),
    "juice-edit": ("Switch to orange juice.", "橙汁", "Juice"),
    "juice-again": ("Actually, I want orange juice.", "橙汁", "Juice"),
    "milk-first": ("Put the milk in the basket.", "牛奶", "Milk"),
    "green": ("Pick up the green block.", "绿块", "Green"),
    "red": ("Switch to the red block.", "红块", "Red"),
    "bottle": ("Pick up the shampoo bottle.", "洗发水", "Shampoo"),
    "car": ("Switch to the toy car.", "玩具车", "Toy car"),
}
NS = 1_000_000


class Clock:
    """Piecewise linear mapping from monotonic nanoseconds to film milliseconds."""

    def __init__(self, voice, steps, changes, mode):
        self.mode = mode
        self.start = voice[0]["start"]
        self.end = steps[-1]["end"]
        self.host = [self.start] + [s["end"] for s in steps[1:]]
        normal = [(u["start"], u["final"]) for u in voice]
        turns = [
            steps[c["first_step"]]["begin"] for c in changes[1:] if c.get("first_step")
        ]
        # Give the eye time to follow the hand just as its command changes.
        slow = [(t - 250 * NS, t + 500 * NS) for t in turns]
        knots = set(self.host)
        for lo, hi in normal + slow:
            knots.update(t for t in (lo, hi) if self.start < t < self.end)
        self.knots = sorted(knots)
        self.movie = [250.0]
        for a, b in zip(self.knots, self.knots[1:]):
            dt = (b - a) / NS
            if mode == "guided" and not any(lo <= a < hi for lo, hi in normal):
                if any(lo <= a < hi for lo, hi in slow):
                    dt = min(115, dt * 1.55)
                elif b <= self.host[1]:
                    dt = min(dt, 850)
                else:
                    # Preserve micro-movements. Do not synthesize in-between poses.
                    dt = min(dt, max(40, min(76, dt * 0.7)))
            self.movie.append(self.movie[-1] + dt)
        self.ticks = [self.at(t) for t in self.host]
        require(
            all(b > a for a, b in zip(self.ticks, self.ticks[1:])),
            "Collapsed physical tick",
        )
        # Tick zero is already visible during the short pre-roll.
        anchors = [0, *self.ticks, self.ticks[-1] + 1200]
        self.pts = [0]
        for a, b in itertools.pairwise(anchors):
            count = max(1, math.ceil((b - a) / 50))
            self.pts.extend(a + round((b - a) * i / count) for i in range(1, count + 1))
        self.duration = self.pts[-1] + 50

    def at(self, ns):
        i = max(0, min(len(self.knots) - 2, bisect.bisect_right(self.knots, ns) - 1))
        a, b = self.knots[i : i + 2]
        r = (ns - a) / (b - a)
        return round(self.movie[i] + r * (self.movie[i + 1] - self.movie[i]))

    def sample(self, ms):
        i = max(0, min(len(self.knots) - 2, bisect.bisect_right(self.movie, ms) - 1))
        a, b = self.movie[i : i + 2]
        left, right = self.knots[i : i + 2]
        t = min(self.end, left + round((right - left) * (ms - a) / (b - a)))
        frame = max(0, bisect.bisect_right(self.ticks, ms) - 1)
        if frame and self.ticks[frame] == ms:
            t = self.host[frame]
        factor = (right - left) / NS / (b - a)
        return t, frame, factor


class Film:
    def __init__(self, root, lang, mode):
        self.lang = lang
        self.cfg = read(root / "config.json")
        require(
            self.cfg["case"] != "live"
            and self.cfg.get("voice") is True
            and self.cfg["policy"] == "actions"
            and not self.cfg["unpaced"],
            "Use public speech fixtures",
        )
        self.summary = verify_episode(root, video=True)
        require(
            self.summary["passed"]
            and self.summary["timeline"][-1]["interrupted_motion"],
            "Expected a verified interruption",
        )
        self.scene = self.cfg["scene"]
        self.model = {
            "4b": "Fast-RUA 4B",
            "9b": "Fast-RUA 9B",
            "gpt-6.3-astra": "GPT-6.3 Astra",
        }[self.cfg["model"]]
        self.steps = rows(root / "steps.jsonl")
        self.voice = read(root / "speech.json")["utterances"]
        self.timeline = self.summary["timeline"]
        self.clock = Clock(self.voice, self.steps, self.timeline, mode)
        self.audio = np.zeros(self.clock.duration * 16, dtype="<i2")
        cues = []
        for voice in self.voice:
            path = CLIPS / (voice["clip"] + ".wav")
            pcm = np.frombuffer(read_pcm(path), dtype="<i2")
            start = self.clock.at(voice["start"])
            require(
                self.clock.at(voice["end"]) - start >= len(pcm) / 16 - 0.51,
                "Shortened voice",
            )
            self.audio[start * 16 : start * 16 + len(pcm)] = pcm
            cues.append(
                {
                    "start_ms": start,
                    "path": "data/voice-v03/" + path.name,
                    "sha256": hashfile(path),
                }
            )
        self.spec = {
            "recording": root.name,
            "source_camera_sha256": hashfile(root / "camera.mp4"),
            "mode": mode,
            "pts_ms": self.clock.pts,
            "duration_ms": self.clock.duration,
            "audio": cues,
            "camera_pts_ms": [0] + self.clock.ticks[1:],
            "steps": len(self.steps) - 1,
            "model": self.cfg["model"],
            "scene": self.scene,
            "edit": self.timeline[-1]["requested_step"],
            "takeover": self.timeline[-1]["first_step"],
        }
        self.requests = {}
        self.queries = {}
        self.moves = []
        for e in rows(root / "events.jsonl"):
            k = e["kind"]
            if k == "request":
                self.requests[e["version"]] = e
            if k == "dispatch":
                img = root / f"q{e['seq']:02d}" / "input.png"
                with Image.open(img) as im:
                    thumb = im.convert("RGB").resize(
                        (120, 90), Image.Resampling.LANCZOS
                    )
                self.queries[e["seq"]] = dict(
                    e, thumb=thumb, parts=[], lines=[], stop=None, cut=None
                )
            if k == "worker":
                q = self.queries[e["id"]]
                if e["event"] == "delta" and not e["stale"]:
                    q["parts"].append((e["received"], e["text"]))
                if e["event"] == "finish":
                    q["stop"] = e["received"]
            if k == "cancel":
                self.queries[e["seq"]]["cut"] = e["logged"]
            if k == "line" and e["move"] is not None:
                self.queries[e["seq"]]["lines"].append(e)
            if k == "start":
                s = self.steps[e["step"] + 1]
                self.moves.append(dict(e, at=s["begin"]))
        for m, nxt in zip(self.moves, self.moves[1:] + [{"step": len(self.steps) - 1}]):
            m["until"] = self.steps[nxt["step"]]["end"]
        self.rail = self.rail_image()

    def tr(self, zh, en):
        return en if self.lang == "en" else zh

    def task(self, v):
        cap = CAPTIONS[self.voice[v - 1]["clip"]]
        return self.tr(*cap[1:])

    def x(self, t):
        frac = (t - self.clock.start) / (self.clock.end - self.clock.start)
        return min(1892, max(148, 148 + round(1744 * frac)))

    def rail_image(self):
        tr = self.tr
        rail = Image.new("RGB", (1920, 240), PAPER)

        def span(i, a, b, v, text="", *, solid=False):
            x, y = self.x(a), 13 + 36 * i
            w = max(3, self.x(b) - x - 2)
            fg, bg = VERSIONS[v]
            bar(rail, x, y, w, 32, fg if solid else bg, min(4, w // 2))
            if text and w >= 48:
                label(
                    rail,
                    x + w // 2,
                    y + 16,
                    text,
                    21,
                    PAPER if solid else fg,
                    "bold",
                    align="c",
                    w=w - 6,
                )

        for i, name in enumerate(
            [
                tr("用户语音", "Voice"),
                tr("语音识别", "ASR"),
                tr("图像请求", "Vision"),
                tr("流式输出", "Stream"),
                tr("解析动作", "Actions"),
                tr("机械臂", "Arm"),
            ]
        ):
            y = 13 + 36 * i
            label(rail, 26, y + 16, name, 23, SOFT, "bold", w=114)
            bar(rail, 146, y, 1748, 32, MIST, 4)
        for u in self.voice:
            v = u["version"]
            pretty = f"v{v}  {self.task(v)}"
            w = self.x(u["end"]) - self.x(u["start"])
            span(0, u["start"], u["end"], v, pretty if w >= 121 else f"v{v}")
            span(1, u["start"], u["final"], v)
            for p in [*u["parts"], {"at": u["final"]}]:
                x = self.x(p["at"])
                bar(rail, x, 49, 4, 32, VERSIONS[v][0])
        for q in self.queries.values():
            v = q["version"]
            end = q["cut"] or q["stop"] or self.clock.end
            span(2, q["started"], end, v, "Q" + str(q["seq"]))
            if q["parts"]:
                span(3, q["parts"][0][0], end, v)
                for t, _ in q["parts"]:
                    bar(rail, self.x(t), 121, 2, 32, VERSIONS[v][0])
            for e in q["lines"]:
                bar(rail, self.x(e["logged"]), 157, 6, 32, VERSIONS[v][0], 2)
        for m in self.moves:
            v = m["version"]
            text = "v" + str(v)
            if self.x(m["until"]) - self.x(m["at"]) > 175:
                text += tr(" 执行中", " active")
            span(5, m["at"], m["until"], v, text, solid=True)
        return rail

    def caption(self, im, t, pts, u):
        tr = self.tr
        v = u["version"]
        bar(im, 0, 684, 912, 160, DARK)
        speaking = u["start"] <= t < u["end"]
        final = t >= u["final"]
        label(im, 30, 723, tr("语音输入", "Speech to text"), 25, "#82e7ce", "bold")
        status = (
            tr("已识别", "Final")
            if final
            else tr("正在听", "Listening")
            if speaking
            else tr("识别中", "Decoding")
            if t > u["end"]
            else tr("就绪", "Ready")
        )
        label(im, 878, 723, f"v{v}  ·  " + status, 24, "#c7d9e2", "bold", align="r")
        text = (
            u["text"]
            if final
            else next((p["text"] for p in reversed(u["parts"]) if p["at"] <= t), "")
        )
        label(im, 30, 771, text or "…", 34, PAPER, "bold", w=835)
        # The translation is withheld until ASR commits the original utterance.
        sub = CAPTIONS[u["clip"]][0] if self.lang == "en" and final else ""
        if self.lang == "zh" and final:
            sub = tr("普通话合成语音  ·  本地流式识别", "")
        label(im, 30, 814, sub, 25, "#c7d9e2", w=825)
        for j in range(49):
            k = (pts - 480 + j * 10) * 16
            group = self.audio[max(0, k) : max(0, k + 160)]
            h = (
                2
                if not len(group)
                else 2
                + round(28 * (np.max(np.abs(group.astype(float))) / 32768) ** 0.65)
            )
            bar(
                im,
                313 + j * 6,
                723 - h // 2,
                4,
                h,
                "#79e2cc" if h > 3 else "#40616b",
                2,
            )

    def query_row(self, im, t, q, i, n):
        tr = self.tr
        y = 69 + 156 * i
        if not q:
            bar(im, 912, y, 1008, 156, "#fcfdfd")
            bar(im, 912, y, 1008, 1, RULE)
            label(im, 973, y + 61, f"{n:02}", 36, "#889da6", "bold", align="c")
            placeholder = (
                tr("正在听第一条指令", "Listening for the first instruction")
                if n == 1
                else tr("等待新画面", "Waiting for a frame")
                if n in self.queries
                else "–"
            )
            label(im, 1050, y + 80, placeholder, 26, SOFT, w=455)
            label(im, 1544, y + 80, "–", 25, SOFT)
            return
        v = q["version"]
        fg, bg = VERSIONS[v]
        stale = q["cut"] is not None and q["cut"] <= t
        old = any(
            r["received"] <= t and r["version"] > v for r in self.requests.values()
        )
        done = q["stop"] is not None and q["stop"] <= t
        if old:
            fg, bg = (WARN, WAIT) if stale else (SOFT, MIST)
        bar(im, 912, y, 1008, 156, bg)
        bar(im, 912, y, 1008, 1, RULE)
        bar(im, 912, y + 1, 7, 155, fg)
        for x in (1026, 1518):
            bar(im, x, y + 20, 1, 116, "#d1dcdf")
        label(im, 973, y + 37, f"{n:02}", 39, fg, "bold", align="c")
        role = tr("观察", "View") if q["view"] == 1 else tr("复看", "Recheck")
        label(im, 973, y + 86, role, 23, fg, "bold", align="c", w=93)
        label(im, 973, y + 125, "v" + str(v), 23, fg, "bold", align="c")
        im.paste(q["thumb"], (1046, y + 32))
        label(
            im,
            1183,
            y + 33,
            tr("第 " + str(q["step"]) + " 步", f"Step {q['step']}") + "  ·  RGB-D",
            23,
            SOFT,
            "bold",
            w=321,
        )
        u = self.voice[v - 1]
        label(im, 1183, y + 79, u["text"], 25, INK, "bold", w=321)
        label(
            im,
            1183,
            y + 121,
            tr("指令 ", "Request ") + f"v{v}  ·  " + self.task(v),
            22,
            fg,
            "bold",
            w=321,
        )
        raw = "".join(s for at, s in q["parts"] if at <= t)
        lines = [
            s
            for s in raw.strip().splitlines()
            if s.strip() and s not in ("OBSERVE", "END")
        ]
        text = lines[-1] if lines else ""
        if not text:
            first, second = (
                ("–", "")
                if stale or done
                else (
                    tr("推理中", "Processing")
                    + ("." * (1 + int((t - q["started"]) // (300 * NS)) % 3)),
                    "",
                )
            )
        elif text.startswith("robot.goto("):
            first = "robot.goto"
            second = text[11:].split(")")[0].strip("(")
        elif text.startswith("robot.gripper("):
            first = "robot.gripper"
            second = text[14:].strip("()'\"")
        elif text.startswith("MOVE "):
            args = text.split(" ")
            first = " ".join(args[:4])
            second = " ".join(args[4:])
        else:
            first, second = text[:20], text[20:40]
        label(im, 1544, y + 34, first, 27, fg, "code", w=354)
        label(im, 1544, y + 79, second, 23, INK, "code", w=354)
        if stale:
            status = tr("已取消", "Cancelled")
        elif old:
            status = tr("指令已更新", "Superseded")
        elif done:
            count = sum(e["logged"] <= t for e in q["lines"])
            status = tr(
                f"{count} 条动作", f"{count} action" + ("s" if count != 1 else "")
            )
        else:
            status = (
                tr("接收中", "Streaming")
                if raw
                else tr("等待输出", "Waiting for output")
            )
        label(im, 1544, y + 123, status, 23, fg, "bold", w=350)

    def table(self, im, t):
        tr = self.tr
        label(im, 974, 35, tr("请求", "Call"), 24, SOFT, "bold", align="c")
        label(im, 1050, 35, tr("模型输入", "Input"), 28, INK, "bold")
        label(im, 1498, 35, tr("节选", "Excerpts"), 22, SOFT, align="r")
        label(im, 1544, 35, tr("模型输出", "Output"), 26, INK, "bold")
        label(im, 1894, 35, self.model, 23, SOFT, "bold", align="r", w=235)
        qs = [q for q in self.queries.values() if q["started"] <= t]
        first = max(1, len(qs) - 3)
        for i in range(4):
            self.query_row(
                im, t, qs[first + i - 1] if first + i <= len(qs) else None, i, first + i
            )
        bar(im, 912, 693, 1008, 1, RULE)
        label(im, 942, 731, tr("模型原文", "Raw output"), 24, INK, "bold")
        q = qs[-1] if qs else None
        tag = (
            NAMES[self.scene]
            + "  ·  "
            + {"libero": "MuJoCo", "robotwin": "SAPIEN", "robodojo": "Isaac Sim 5.1"}[
                self.scene
            ]
        )
        label(im, 1890, 731, tag, 24, SOFT, "bold", align="r")
        lines = []
        if q:
            raw = "".join(s for at, s in q["parts"] if at <= t)
            lines = [
                s for s in raw.splitlines() if s.strip() and s not in ("OBSERVE", "END")
            ][-2:]
        if not lines:
            label(
                im,
                942,
                789,
                tr("等待第一段输出", "Waiting for the first token"),
                25,
                SOFT,
            )
        for i, line in enumerate(lines):
            label(
                im,
                942,
                778 + i * 39,
                line,
                22,
                INK if i == len(lines) - 1 else SOFT,
                "code",
                w=948,
            )
        bar(im, 0, 844, 1920, 1, RULE)

    def stages(self, im, t, frame, factor, u):
        tr = self.tr
        v = u["version"]
        request = self.requests[v]
        received = request["received"]
        fg, bg = VERSIONS[v]
        time = self.timeline[v - 1]
        dispatch = next(q for q in self.queries.values() if q["version"] == v)

        def mark(k):
            val = time.get(k)
            return None if val is None else received + round(val * NS)

        stamps = [
            u["end"],
            received,
            dispatch["logged"],
            mark("first_delta_ms"),
            mark("first_line_ms"),
            mark("control_ms"),
        ]

        def value(at):
            return "–" if at is None else f"+{(at - received) / 1e9:.3f} s"

        values = [
            tr("普通话", "Mandarin"),
            self.task(v),
            tr("第 " + str(dispatch["step"]) + " 步", "Step " + str(dispatch["step"])),
            *[value(at) for at in stamps[3:]],
        ]
        names = [
            tr("语音输入", "Speech"),
            tr("识别结果", "Transcript"),
            tr("模型输入", "Frame"),
            tr("首段输出", "First text"),
            tr("首条动作", "Action"),
            tr("控制接管", "Control"),
        ]
        label(im, 26, 891, tr("最新", "Latest"), 24, SOFT, "bold")
        label(im, 26, 944, "v" + str(v), 35, fg, "bold")
        for i, (key, at, val) in enumerate(zip(names, stamps, values)):
            x = 176 + 289 * i
            done = at is not None and t >= at
            prev = u["start"] if i == 0 else stamps[i - 1]
            active = not done and prev is not None and t >= prev
            c, fill = (fg, bg) if done else (WARN, WAIT) if active else (SOFT, MIST)
            if i:
                bar(im, x - 19, 917, 20, 3, c if done else RULE)
            bar(im, x, 862, 270, 112, fill, 10)
            label(im, x + 135, 891, key, 24, c, "bold", align="c", w=252)
            text = val if done else tr("进行中", "Working") if active else "–"
            label(im, x + 135, 934, text, 27, c, "bold", align="c", w=248)
            if done:
                bar(im, x + 9, 964, 252, 5, c, 2)
            elif active:
                ratio = (
                    (t - prev) / (at - prev)
                    if at and at > prev
                    else 1 - math.exp(-(t - prev) / 2e9)
                )
                pos = 10 + int(246 * min(1, ratio))
                bar(im, x + 9, 964, pos - 6, 5, c, 2)
                disk(im, x + pos, 966, 6, c)
        m = next((a for a in reversed(self.moves) if a["at"] <= t), None)
        owner = m["version"] if m else 0
        colour = VERSIONS[owner][0] if owner else DARK
        bar(im, 0, 992, 1920, 88, colour)
        label(im, 27, 1035, tr("机械臂", "Arm"), 25, PAPER, "bold")
        label(im, 155, 1035, f"v{owner}" if owner else "–", 32, PAPER, "bold")
        cmd = m["line"] if m else tr("等待第一条动作", "Waiting for the first action")
        label(im, 229, 1035, cmd, 23, PAPER, "code", w=866)
        if t >= self.clock.end:
            p = self.summary["physical"]
            state = (
                tr("已放入篮子", "In basket")
                if self.scene == "libero"
                else tr("已抬起 ", "Lifted ") + f"{100 * p['lift_m']:.2f} cm"
            )
        elif m and t > m["until"]:
            state = tr("等待下一条动作", "Holding position")
        elif owner and owner != v:
            state = (
                tr(
                    f"继续执行 v{owner}，等待 v{v}",
                    f"Running v{owner} until v{v} is ready",
                )
                if t >= received
                else tr(f"执行 v{owner}，正在听", f"Running v{owner} while listening")
            )
        elif (
            m
            and t - m["at"] < 1_100_000_000
            and m["index"] == 0
            and owner > 1
            and m["step"] + 1 == time["first_step"]
        ):
            state = tr(
                f"第 {m['step'] + 1} 步接管", f"Takeover at step {m['step'] + 1}"
            )
        else:
            state = tr(
                f"第 {frame} / {len(self.steps) - 1} 步",
                f"Step {frame} / {len(self.steps) - 1}",
            )
        label(im, 1126, 1035, state, 24, PAPER, "bold", w=405)
        wall = max(0, (t - self.clock.start) / 1e9)
        label(im, 1560, 1035, f"{wall:.2f} s", 25, PAPER, "bold", w=154)
        rate = (
            tr("结束", "End")
            if t >= self.clock.end
            else tr("原速", "Real time")
            if self.clock.mode == "host" or u["start"] <= t <= u["final"]
            else tr("变速回放", "Guided")
        )
        label(im, 1893, 1035, rate, 25, PAPER, "bold", align="r", w=155)

    def draw(self, pts, camera):
        t, n, speed = self.clock.sample(pts)
        im = Image.new("RGB", (1920, 1320), PAPER)
        im.paste(camera, (0, 0))
        u = next((u for u in reversed(self.voice) if u["start"] <= t), self.voice[0])
        self.caption(im, t, pts, u)
        self.table(im, t)
        self.stages(im, t, n, speed, u)
        im.paste(self.rail, (0, 1080))
        x = self.x(t)
        bar(im, x - 5, 1088, 10, 221, PAPER)
        bar(im, x - 2, 1088, 5, 221, DARK)
        disk(im, x, 1089, 8, DARK)
        return im

    def render(self, root, dest, previews=False):
        clock = self.clock
        focus = clock.at(self.requests[2]["received"])
        change = clock.ticks[self.timeline[-1]["first_step"]]
        tests = [
            0,
            1150,
            focus - 300,
            focus + 340,
            change + 215,
            clock.ticks[-1] - 1100,
            clock.pts[-1],
        ]
        stills = {
            min(clock.pts, key=lambda p: abs(p - a)): i for i, a in enumerate(tests)
        }
        dest.parent.mkdir(exist_ok=True, parents=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as work:
            tmp = Path(work) / "silent.mp4"
            if not previews:
                movie = Movie(tmp)
                movie.stream.height = 1320
                movie.stream.options = {
                    **movie.stream.options,
                    "threads": "4",
                    "crf": "17",
                    "preset": "veryfast",
                }
            try:
                with av.open(str(root / "camera.mp4")) as src:
                    src.streams.video[0].thread_count = 2
                    images = iter(src.decode(video=0))
                    last = -1
                    for pts in clock.pts:
                        n = clock.sample(pts)[1]
                        if last != n:
                            require(last + 1 == n, "Omitted source frame")
                            raw = next(images)
                            last = n
                            if previews:
                                camera = None
                            else:
                                camera = raw.to_image().resize(
                                    (912, 684), Image.Resampling.LANCZOS
                                )
                        if previews and pts not in stills:
                            continue
                        if camera is None:
                            camera = raw.to_image().resize(
                                (912, 684), Image.Resampling.LANCZOS
                            )
                        im = self.draw(pts, camera)
                        if previews:
                            im.resize((1100, 756), Image.Resampling.LANCZOS).save(
                                dest.parent / f"{dest.stem}-{stills[pts]}.png"
                            )
                        else:
                            movie.put(im, pts)
                    require(
                        next(images, None) is None and last + 1 == len(self.steps),
                        "Mismatched last frame",
                    )
            finally:
                if not previews:
                    movie.close()
            if not previews:
                # The only audio is the ASR input, including its original silence.
                subprocess.run(
                    [
                        imageio_ffmpeg.get_ffmpeg_exe(),
                        "-nostdin",
                        "-loglevel",
                        "error",
                        "-n",
                        "-i",
                        str(tmp),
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
                        "128k",
                        "-movflags",
                        "+faststart",
                        str(dest),
                    ],
                    input=self.audio.tobytes(),
                    check=True,
                )
                dest.with_suffix(".json").write_text(
                    json.dumps(self.spec, indent=2) + "\n", encoding="utf8"
                )
        print(
            dest.name,
            len(self.steps),
            "source frames,",
            len(clock.pts),
            "display frames,",
            clock.duration,
            "ms",
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("episode", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--lang", choices=("zh", "en"), required=True)
    p.add_argument("--mode", choices=("host", "guided"), default="guided")
    p.add_argument("--preview", action="store_true")
    args = p.parse_args()
    film = Film(args.episode, args.lang, args.mode)
    film.render(args.episode, args.output, args.preview)


if __name__ == "__main__":
    main()
