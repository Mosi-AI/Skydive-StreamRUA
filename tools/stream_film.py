"""Render the legacy mixed-input recording and its six-lane timeline."""

from __future__ import annotations

import argparse
import itertools
import tempfile
from hashlib import sha256
from pathlib import Path

import av
import numpy as np
from PIL import Image

from streamrua.camera.audit import require, streams
from tools.camera_live import MEDIA, Movie, View, bar, label
from tools.inside.render import disk
from tools.stream_audio import inspect, mux, track
from tools.stream_clock import STAGES, verify

INK = "#132d37"
DARK = "#102c35"
SOFT = "#506774"
FAINT = "#83929c"
PAPER = "#ffffff"
MIST = "#f3f6f6"
RULE = "#dde6e8"
WARN = "#a14015"
ACTIVE = "#087464"
VERSIONS = {
    0: (SOFT, "#ecf1f3"),
    1: ("#344a68", "#dce5f1"),
    2: ("#264da2", "#d9e6ff"),
    3: ("#995217", "#ffdfb4"),
    4: ("#00695b", "#b9ede1"),
}
BG = {1: "#f3f6fc", 2: "#eaf1ff", 3: "#fff4df", 4: "#e2f7f2"}


class Film(View):
    code = "mixed"

    @staticmethod
    def validate(d):
        jobs, _ = streams(d, strict=True)
        return [q for q in jobs.values() if q["task"] == "plan"], jobs

    def __init__(self, lang, real):
        self.real = real
        super().__init__(lang)

    def configure(self):
        tr = self.tr
        self.clock = verify(self.d, self.real)
        self.waves = track(self.clock)
        self.lookups = {s["step"]: s for s in self.d["steps"]}
        self.owners = {s["version"]: s for s in self.plans}
        self.by_lane = [
            [q for q in self.jobs.values() if q["worker"] == i] for i in range(4)
        ]
        self.discarded = {
            e["seq"]: e["ts"] for e in self.d["events"] if e["event"] == "discard"
        }
        self.reviews = {e["seq"]: e["ts"] for e in self.review if e["agree"]}
        self.gpus = [q["cuda_index"] for q in self.d["config"]["replicas"]]
        self.voice = []
        for r in self.d["events"]:
            if r["event"] == "voice_start":
                uid = r["utterance"]
                history = [e for e in self.d["events"] if e.get("utterance") == uid]
                self.voice.append(
                    (
                        r,
                        next(e for e in history if e["event"] == "voice_final"),
                        [e for e in history if e["event"] == "voice_partial"],
                    )
                )
        self.icons = {
            k: im.resize((82, 82), Image.Resampling.LANCZOS)
            for k, im in self.tiles.items()
        }
        self.thumbs = {
            k: im.crop((0, 0, 640, 480)).resize((120, 90), Image.Resampling.LANCZOS)
            for k, im in self.frames.items()
        }
        self.roles = {
            "resolve": tr("理解", "Intent"),
            "vision": tr("看图", "Vision"),
            "plan": tr("计划", "Plan"),
            "motion": tr("动作", "Moves"),
            "check": tr("复核", "Check"),
        }
        self.short = {
            1: tr("拿橙汁", "Juice"),
            2: tr("换牛奶", "Milk"),
            3: tr("放回", "Return"),
            4: tr("最初那盒", "First carton"),
        }
        self.meaning = {
            "D A": tr("牛奶送到篮子", "Milk to basket"),
            "G A": tr("橙汁送到篮子", "Juice to basket"),
        }
        self.rail = self.make_rail()

    def make_rail(self):
        tr = self.tr
        im = Image.new("RGB", (1920, 240), PAPER)
        self.segments = []
        frames = self.clock["frames"]

        def lane(f, i):
            if i in (0, 5):
                ver = f["version" if i == 0 else "arm"]
                return (ver, "order" if i == 0 else "arm", 0) if ver else None
            call = f["lanes"][i - 1]
            if not call:
                return
            seq = call["seq"]
            q = self.jobs[seq]
            kind = call["running"]
            if kind == "vision" and q["task"] == "check":
                kind = "check"
            return q["version"], kind, seq

        names = [
            tr("指令", "User"),
            *["GPU " + str(g) for g in self.gpus],
            tr("机械臂", "Arm"),
        ]
        for i, title in enumerate(names):
            y = 13 + i * 36
            label(im, 26, y + 15, title, 24, SOFT, "bold", w=106)
            bar(im, 146, y, 1749, 32, MIST, 4)
            segments = [
                (k, next(group)["at"])
                for k, group in itertools.groupby(frames, lambda f, i=i: lane(f, i))
            ]
            for (item, a), (_, b) in zip(
                segments, segments[1:] + [(None, self.clock["duration"])]
            ):
                if not item:
                    continue
                ver, kind, _seq = item
                l = self.pos(a)
                r = self.pos(b)
                fg, bg = VERSIONS[ver]
                arm = kind == "arm"
                bar(
                    im,
                    l,
                    y,
                    max(2, r - l - 2),
                    32,
                    fg if arm else bg,
                    3 if r - l >= 14 else 0,
                )
                name = (
                    self.short[ver]
                    if i == 0
                    else tr("执行", "active")
                    if arm
                    else self.roles[kind]
                )
                text = f"v{ver}  {name}"
                width = r - l
                if width >= 96 or width >= 64 and self.lang == "zh":
                    if width < 133 and i not in (0, 5):
                        text = name
                    if width < 100 and i == 0:
                        text = f"v{ver}"
                    label(
                        im,
                        (l + r) / 2,
                        y + 15,
                        text,
                        22,
                        PAPER if arm else fg,
                        "bold",
                        align="c",
                        w=width - 7,
                    )
                self.segments.append((a, b, l, r, y, fg))
        return im

    def pos(self, at):
        return 146 + round(1749 * at / self.clock["duration"])

    def timeline(self, im, f):
        im.paste(self.rail, (0, 1080))
        t = f["at"]
        x = self.pos(t)
        for a, b, l, r, y, fg in self.segments:
            if a <= t < b:
                bar(im, l, 1080 + y + 28, max(2, r - l - 2), 4, fg)
        bar(im, x - 4, 1089, 9, 222, PAPER)
        bar(im, x - 2, 1088, 5, 221, DARK)
        disk(im, x, 1089, 8, DARK)

    def describe_action(self, line):
        tr = self.tr
        if not line:
            return tr("正在读取第一张图", "Reading the first frame")
        if line == "OPEN":
            return tr("松开夹爪", "Open gripper")
        if line == "CLOSE":
            return tr("合上夹爪", "Close gripper")
        _, k, z = line.split()
        return {
            "G": tr("橙汁原位", "Juice origin"),
            "D": tr("牛奶原位", "Milk origin"),
            "A": tr("篮子", "Basket"),
        }[k] + f"   ·   {z} mm"

    def subtitle(self, im, f):
        t = f["ns"]
        v = f["version"]
        tr = self.tr
        bar(im, 0, 684, 912, 160, DARK)
        voice = next(
            (
                (e, end, parts)
                for e, end, parts in self.voice
                if e["ts"] <= t < end["ts"]
            ),
            None,
        )
        source = tr("语音转写", "Speech to text") if v in (2, 3) else tr("文字", "Text")
        text = self.turns[v - 1]["text"]
        en = [
            "Put the juice in the basket.",
            "Switch to milk.",
            "Put what you’re holding back.",
            "Put the first carton I asked for in the basket.",
        ][v - 1]
        tint = "#82e7ce"
        if voice:
            _e, _end, parts = voice
            phrase = next((p["text"] for p in reversed(parts) if p["ts"] <= t), "")
            text = (phrase + "…") if phrase else tr("正在听…", "Listening…")
            source = tr("本地语音识别", "Local speech recognition")
            tag = tr("转写中", "Listening")
            tint = "#ffdb96"
            en = ""
            ix = f["at"] * 16
            for j in range(28):
                start = ix + (j - 14) * 380
                chunk = self.waves[start : start + 380].astype(float)
                amp = min(1, float(np.sqrt(np.mean(chunk**2))) / 4200)
                h = 4 + round(34 * amp)
                bar(im, 656 + j * 8, 725 - h / 2, 5, h, tint, 2)
        else:
            tag = f"v{v}"
            if f["arm"] != v and f["arm"]:
                tag += tr("  ·  待接手", "  ·  Pending")
            elif f["arm"] == v:
                tag += tr("  ·  执行中", "  ·  In control")
        label(im, 30, 723, source, 26, tint, "bold", w=334)
        label(
            im,
            878 if not voice else 588,
            723,
            tag,
            25,
            "#c7d9e2",
            "bold",
            align="r",
            w=315,
        )
        label(
            im,
            30,
            788 if self.lang == "zh" else 772,
            text,
            43 if self.lang == "zh" else 32,
            PAPER,
            "bold",
            w=855,
        )
        if self.lang == "en":
            label(im, 30, 815, en, 27, "#c7d9e2", w=852)

    def header(self, im):
        tr = self.tr
        label(im, 974, 35, "GPU", 24, SOFT, "bold", align="c")
        label(im, 1050, 35, tr("模型输入", "Input"), 28, INK, "bold")
        label(im, 1510, 35, tr("节选", "Excerpts"), 22, SOFT, align="r")
        label(im, 1544, 35, tr("模型输出", "Output"), 28, INK, "bold")
        label(im, 1894, 35, "Fast-RUA 9B", 23, SOFT, "bold", align="r")
        bar(im, 912, 692, 1008, 1, RULE)
        label(im, 940, 741, tr("首帧特写", "Crops"), 24, INK, "bold", w=126)
        label(im, 940, 793, tr("字母编号", "First RGB"), 22, SOFT, w=126)
        for j, (k, icon) in enumerate(self.icons.items()):
            x = 1076 + j * 93
            im.paste(icon, (x, 707))
            label(im, x + 41, 814, k, 23, INK, "bold", align="c")
        for j, k in enumerate(("A", "D", "G")):
            label(
                im,
                1746,
                728 + 42 * j,
                k + "  " + self.active_labels[k],
                25,
                INK,
                "bold",
                w=151,
            )

    def row(self, im, f, i):
        t = f["ns"]
        tr = self.tr
        y = 68 + i * 156
        lane = f["lanes"][i]
        q = next((q for q in reversed(self.by_lane[i]) if q["ts"] <= t), None)
        bar(im, 912, y, 1008, 1, RULE)
        if not q:
            label(im, 974, y + 57, str(self.gpus[i]), 43, FAINT, "bold", align="c")
            label(
                im,
                974,
                y + 111,
                tr("复核", "Check") if i < 2 else tr("决策", "Plan"),
                24,
                SOFT,
                "bold",
                align="c",
            )
            label(
                im,
                1050,
                y + 76,
                tr("等待新画面", "Waiting for a frame")
                if i < 2
                else tr("等待指令", "Waiting for input"),
                27,
                SOFT,
            )
            label(im, 1544, y + 76, "–", 30, FAINT)
            return
        v = q["version"]
        seq = q["seq"]
        late = t >= self.discarded.get(seq, float("inf"))
        checked = t >= self.reviews.get(seq, float("inf"))
        running = lane and lane["seq"] == seq
        moves = [r["line"] for r in q["lines"] if r["received_ns"] <= t]
        ready = [k for k in STAGES[:3] if q.get(k) and q[k]["received_ns"] <= t]
        # Keep the previous complete result readable until the next reply.
        kind = (
            "motion"
            if moves
            else ready[-1]
            if ready
            else ("resolve" if q.get("resolve") else "vision")
        )
        if running and lane["running"] == "vision" and q["task"] == "check":
            kind = "vision"
        if q[kind]["start_ns"] > t:
            kind = None
        fg = SOFT if late else VERSIONS[v][0]
        bg = (
            MIST
            if late
            else BG[v]
            if running or q["task"] == "plan" and v == f["version"]
            else PAPER
        )
        bar(im, 912, y + 1, 1008, 155, bg)
        if running:
            bar(im, 912, y + 1, 7, 155, fg)
        bar(im, 1027, y + 20, 1, 115, RULE)
        bar(im, 1524, y + 20, 1, 115, RULE)
        label(im, 974, y + 38, str(self.gpus[i]), 40, fg, "bold", align="c")
        role = "check" if q["task"] == "check" else kind or "resolve"
        label(im, 974, y + 87, self.roles[role], 24, fg, "bold", align="c", w=96)
        label(im, 974, y + 127, f"v{v}", 24, fg, "bold", align="c")
        if kind is None:
            label(im, 1050, y + 73, tr("准备本轮输入", "Preparing input"), 27, SOFT)
            label(im, 1544, y + 73, "–", 30, FAINT)
            return
        prompt = q[kind]["prompt"].split("<|im_end|>")[0].splitlines()
        if kind == "vision":
            im.paste(self.thumbs[seq], (1046, y + 31))
            label(
                im,
                1183,
                y + 33,
                tr(f"第 {q['step']} 步  +  特写", f"Step {q['step']} + crops"),
                23,
                SOFT,
                "bold",
                w=332,
            )
            label(im, 1183, y + 78, prompt[-2], 25, INK, "bold", w=330)
            label(im, 1183, y + 120, prompt[-1], 26, INK, "bold", w=330)
        elif kind == "resolve":
            label(
                im,
                1050,
                y + 46,
                tr(
                    f"对话  v1 – v{v}    ·    最新一句",
                    f"Dialogue  v1 – v{v}    ·    Latest",
                ),
                24,
                SOFT,
                "bold",
                w=457,
            )
            label(im, 1050, y + 104, q["messages"][-1], 30, INK, "bold", w=457)
        else:
            hint = (
                tr("夹持状态和看图结果", "Grip and selected regions")
                if kind == "plan"
                else tr("夹持状态和计划", "Grip and plan")
            )
            label(im, 1050, y + 44, hint, 24, SOFT, "bold", w=452)
            label(im, 1050, y + 103, prompt[-1], 28, INK, "bold", w=459)
        if kind not in ready and not moves:
            label(im, 1544, y + 54, tr("处理中", "Processing"), 29, fg, "bold")
            label(
                im,
                1544,
                y + 103,
                tr("理解对话", "Reading dialogue")
                if kind == "resolve"
                else tr("看图选择", "Choosing from RGB"),
                24,
                SOFT,
            )
            return
        if kind == "motion":
            line = (
                (self.lookups[f["step"]]["control"] or {}).get("line")
                if v == f["arm"]
                else moves[0]
            )
            require(line in moves, "Premature action")
            text = line
            hint = self.describe_action(line)
        else:
            text = q[kind]["text"]
            if kind == "resolve":
                hint = {
                    2: tr("换成牛奶", "Switch to milk"),
                    3: tr("误读了放回要求", "Return misunderstood"),
                    4: tr("最初要的是橙汁", "The first order was juice"),
                }[v]
            elif kind == "vision":
                hint = self.meaning[text]
            else:
                hint = {
                    1: tr("送橙汁", "Deliver juice"),
                    2: tr("还橙汁，送牛奶", "Return juice, take milk"),
                    3: tr("计划无效", "Invalid plan"),
                    4: tr("还牛奶，送橙汁", "Return milk, take juice"),
                }[v]
        if late:
            status = tr("已丢弃", "Discarded")
        elif checked:
            status = tr("复核一致", "Confirmed")
        elif v == 3 and f["version"] > 3:
            status = tr("被 v4 替代", "Replaced by v4")
        elif kind == "motion":
            status = (
                tr("机械臂执行中", "In control")
                if v == f["arm"]
                else tr("等待交接", "Awaiting handover")
            )
        elif running and lane["running"] != kind:
            name = self.roles[lane["running"]]
            status = tr("正在" + name, "Next   " + name)
        else:
            status = tr("已返回", "Received")
        label(
            im,
            1544,
            y + 34,
            text,
            32,
            fg,
            "bold" if kind == "resolve" else "code",
            w=351,
        )
        label(im, 1544, y + 80, hint, 25, INK, "bold", w=351)
        label(im, 1544, y + 124, status, 23, fg if not late else SOFT, "bold", w=350)

    def stages(self, im, f):
        tr = self.tr
        t = f["ns"]
        v = f["version"]
        arm = f["arm"]
        n = f["step"]
        q = self.owners[v]
        fg, _tint = VERSIONS[v]
        m = self.turns[v - 1]["received_ns"]

        def received(k):
            return q[k]["received_ns"] if q.get(k) else float("inf")

        end = [
            m,
            received("resolve") if v != 1 else m,
            received("vision"),
            received("plan"),
            q["lines"][0]["received_ns"] if q["lines"] else float("inf"),
            self.lookups[self.commits[v]["after_step"] + 1]["begin_ns"]
            if v in self.commits
            else float("inf"),
        ]
        captions = [
            tr("收到指令", "Request"),
            tr("理解对话", "Intent"),
            tr("看图选择", "Vision"),
            tr("制定计划", "Plan"),
            tr("第一行动作", "First move"),
            tr("交接", "Control"),
        ]
        values = [
            tr("语音", "Voice") if v in (2, 3) else tr("文字", "Text"),
            tr("送橙汁", "Deliver juice")
            if v in (1, 4)
            else tr("送牛奶", "Deliver milk"),
            q["vision"]["text"],
            q["plan"]["text"],
            q["lines"][0]["line"] if q["lines"] else "",
            {1: tr("启动 v1", "Start v1"), 2: "v1 → v2", 3: "–", 4: "v2 → v4"}[v],
        ]
        bar(im, 0, 844, 1920, 148, PAPER)
        bar(im, 0, 844, 1920, 2, RULE)
        label(im, 27, 890, tr("最新指令", "Latest"), 25, SOFT, "bold", w=137)
        label(im, 27, 944, f"v{v}", 38, fg, "bold")
        for i, (name, stop) in enumerate(zip(captions, end)):
            x = 176 + i * 289
            active = t < stop and i > 0 and t >= end[i - 1]
            done = t >= stop
            c = fg if done else WARN if active else SOFT
            bar(
                im,
                x,
                862,
                270,
                112,
                BG[v] if done else "#fff0d8" if active else MIST,
                10,
            )
            label(im, x + 135, 891, name, 24, c, "bold", align="c", w=239)
            val = values[i] if done else tr("处理中", "Working") if active else "–"
            label(
                im,
                x + 135,
                933,
                val,
                28,
                c,
                "code" if done and i in (2, 3, 4) else "bold",
                align="c",
                w=250,
            )
            if i < 5:
                bar(im, x + 270, 917, 19, 3, c if done else RULE)
            if done or active:
                width = (
                    252
                    if done
                    else max(2, round(252 * (t - end[i - 1]) / (stop - end[i - 1])))
                )
                bar(im, x + 9, 964, width, 5, c, 2)
                if active:
                    disk(im, x + 9 + width, 966, 6, c)
        command = (self.lookups[n]["control"] or {}).get("line")
        owner = VERSIONS[arm][0] if arm else DARK
        bar(im, 0, 992, 1920, 88, owner)
        label(im, 27, 1035, tr("机械臂", "Arm"), 26, PAPER, "bold")
        label(
            im,
            174,
            1035,
            f"v{arm}  {command}" if arm else tr("准备中", "Starting"),
            33,
            PAPER,
            "code" if arm else "bold",
            w=343,
        )
        label(im, 536, 1035, self.describe_action(command), 26, PAPER, "bold", w=314)
        if v > arm and arm:
            note = tr(
                f"继续执行 v{arm}，等待 v{v}", f"Executing v{arm} until v{v} is ready"
            )
        elif arm == 4 and n < 469:
            note = tr("v3 未执行，v4 已接手", "v3 skipped, v4 in control")
        elif arm == 4 and n >= 752:
            note = tr("牛奶归位，橙汁入篮", "Milk back, juice delivered")
        else:
            note = tr(f"第 {n} 步", f"Step {n}")
        label(im, 875, 1035, note, 27, PAPER, "bold", w=424)
        stamp = f"{(t - self.origin) / 1e9:.3f} s"
        timing = tr("实测   ", "Run   ") + stamp
        if v == 4 and arm != 4:
            timing = f"v4   +{(t - m) / 1e6:.1f} ms"
        if arm == 4 and n < 469:
            timing = (
                tr("接手  ", "Switch  ")
                + f"{(self.lookups[430]['begin_ns'] - m) / 1e6:.1f} ms"
            )
        label(im, 1330, 1035, timing, 25, PAPER, "bold", w=322)
        speed = (
            tr("原速", "Real time")
            if self.real
            else tr("结果定格", "Final hold")
            if n == 777
            else tr("语音原速", "Speech 1×")
            if any(e["ts"] <= t < finish["ts"] for e, finish, _ in self.voice)
            else tr("决策慢放", "Slow motion")
            if v != arm or 430 <= n < 433
            else tr("搬运加速", "Faster motion")
        )
        label(im, 1893, 1035, speed, 25, PAPER, "bold", align="r", w=233)

    def frame(self, f, rgb):
        im = Image.new("RGB", (1920, 1320), PAPER)
        im.paste(rgb, (0, 0))
        self.subtitle(im, f)
        self.header(im)
        for i in range(4):
            self.row(im, f, i)
        self.stages(im, f)
        self.timeline(im, f)
        return im


def name(real, lang):
    base = "legacy-camera-stream-real" if real else "legacy-camera-stream"
    return base + ("-en" if lang == "en" else "")


def validate(path, clock):
    with av.open(str(path)) as f:
        f.streams.video[0].thread_count = 2
        stamps = [frame.pts * frame.time_base * 1000 for frame in f.decode(video=0)]
        require(
            stamps == [r["at"] for r in clock["frames"]], "Presentation times changed"
        )
    print(
        path.name,
        len(stamps),
        inspect(path, clock),
        sha256(path.read_bytes()).hexdigest(),
        flush=True,
    )


def render(dest, lang, real):
    film = Film(lang, real)
    stem = name(real, lang)
    dest.mkdir(exist_ok=False, parents=True)
    target = dest / (stem + ".mp4")
    cues = {e["at"]: e["key"] for e in film.clock["cues"]}
    by_step = {}
    for r in film.clock["frames"]:
        by_step.setdefault(r["step"], []).append(r)
    with tempfile.TemporaryDirectory() as folder:
        video = Path(folder) / "legacy-samples.mp4"
        movie = Movie(video)
        movie.stream.height = 1320
        try:
            with av.open(str(MEDIA / film.d["video"])) as src:
                src.streams.video[0].thread_count = 2
                for frame, row, at in zip(
                    src.decode(video=0), film.d["steps"], film.d["times"], strict=True
                ):
                    require(
                        frame.pts * frame.time_base * 1000 == at, "Camera timestamps"
                    )
                    pic = frame.to_image().resize((912, 684), Image.Resampling.LANCZOS)
                    for f in by_step[row["step"]]:
                        im = film.frame(f, pic)
                        movie.put(im, f["at"])
                        if f["at"] in cues:
                            k = cues[f["at"]]
                            print(k, f["step"], f["at"], flush=True)
                            if k == "peak" and not real:
                                cover = (
                                    "legacy-camera-stream-cover"
                                    + ("-en" if lang == "en" else "")
                                    + ".webp"
                                )
                                im.save(dest / cover, quality=94, method=5)
        finally:
            movie.close()
        mux(video, target, film.clock)
    validate(target, film.clock)


def preview(dest, lang):
    """Animated repository preview from the same MP4, thinner during transport."""
    film = Film(lang, False)
    clock = film.clock
    path = dest / (name(False, lang) + ".mp4")
    captures = {e["at"] for e in clock["cues"]}
    stamps = []
    images = []
    with av.open(str(path)) as src:
        src.streams.video[0].thread_count = 2
        for f in src.decode(video=0):
            t = round(f.time * 1000)
            if (
                t not in captures
                and stamps
                and (
                    t - stamps[-1] < 265
                    or min(s for s in captures | {clock["duration"]} if s > t) - t < 110
                )
            ):
                continue
            stamps.append(t)
            images.append(f.to_image().resize((1024, 704), Image.Resampling.LANCZOS))
    require(captures <= set(stamps), "Preview lacks a decision point")
    times = [b - a for a, b in zip(stamps, stamps[1:] + [clock["duration"]])]
    target = path.with_suffix(".webp")
    images[0].save(
        target,
        save_all=True,
        append_images=images[1:],
        quality=79,
        loop=0,
        method=3,
        duration=times,
    )
    with Image.open(target) as image:
        total = 0
        seen = set()
        for i in range(image.n_frames):
            image.seek(i)
            image.load()
            seen.add(total)
            total += image.info["duration"]
    require(captures <= seen and total == clock["duration"], "Preview timing changed")
    print(target.name, total, "ms", len(stamps), "samples", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("--lang", choices=("zh", "en"), default="zh")
    p.add_argument("--real", action="store_true")
    p.add_argument(
        "--preview",
        action="store_true",
        help="Build the README preview beside the slow film",
    )
    opts = p.parse_args()
    if opts.preview:
        preview(opts.dest, opts.lang)
    else:
        render(opts.dest, opts.lang, opts.real)


if __name__ == "__main__":
    main()
