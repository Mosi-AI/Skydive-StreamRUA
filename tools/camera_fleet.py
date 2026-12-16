"""Four independent Fast-RUA replicas and their recorded calls.

The full edition preserves all presentation timestamps. The focused edition
uses the same frames in order and adds marked reading holds near the last edit.
"""

from __future__ import annotations

import argparse
import av
from hashlib import sha256
from pathlib import Path

from streamrua.camera.audit import streams, require
from .camera_parallel import summarize
from .camera_live import (
    View,
    MEDIA,
    Movie,
    label,
    bar,
    NAVY,
    SOFT,
    BLUE,
    SKY,
    JADE,
    MINT,
    AMBER,
    PEACH,
    PALE,
)

PURPLE = "#684d95"
LILAC = "#efeafa"
HOLDS = {
    404: 900,
    407: 1500,
    410: 1300,
    413: 2200,
    416: 1500,
    421: 1450,
    425: 1450,
    428: 2000,
    430: 1550,
}


def schedule(d, focus=False):
    """Map each film sample to one recorded camera and control sample."""
    offset = 0
    for i, r in enumerate(d["steps"]):
        n = r["step"]
        if focus and not 386 <= n <= 461:
            continue
        if focus and n == 386:
            offset = -d["times"][i]
        yield i, d["times"][i] + offset
        if focus:
            offset += HOLDS.get(n, 0)


class Fleet(View):
    code = "relay"
    keyframes = (
        12,
        65,
        147,
        163,
        241,
        383,
        404,
        407,
        410,
        413,
        416,
        421,
        425,
        428,
        430,
        461,
        520,
        680,
        769,
    )

    @staticmethod
    def validate(d):
        jobs, _ = streams(d, strict=True)
        return [q for q in jobs.values() if q["task"] == "plan"], jobs

    def configure(self):
        self.report = summarize(self.d)
        self.sequences = [[] for _ in range(4)]
        self.gloss = [
            "Juice to basket",
            "Switch to milk",
            "Put it back",
            "Deliver the first one",
        ]
        self.palettes = {
            0: (NAVY, PALE),
            1: (BLUE, SKY),
            2: (PURPLE, LILAC),
            4: (JADE, MINT),
        }
        self.thumbs = {
            i: pic.crop((0, 0, 640, 480)).resize((108, 81))
            for i, pic in self.frames.items()
        }
        for q in self.jobs.values():
            self.sequences[q["worker"]].append(q)
        self.retired = {
            r["seq"]: r["ts"] for r in self.d["events"] if r["event"] == "discard"
        }
        self.delay = {
            e["version"]: round(e["latency_ns"] / 1e6)
            for e in self.report["edits"]
            if e["first"]
        }

    def dialogue(self, im, active, requested):
        tr = self.tr
        for version, turn in enumerate(self.turns[:requested], 1):
            y = 116 + 48 * (version - 1)
            fg, bg = (
                self.palettes[active]
                if version == active
                else (AMBER, PEACH)
                if version == requested or version == 3
                else (SOFT, PALE)
            )
            state = (
                tr("执行中", "Active")
                if version == active
                else (
                    tr("处理中", "Pending")
                    if version == requested
                    else tr("未执行", "Skipped")
                    if version == 3
                    else tr("已交接", "Retired")
                )
            )
            bar(im, 1144, y, 726, 42, bg, 6)
            bar(im, 1144, y, 5, 42, fg, 2)
            label(im, 1165, y + 21, f"v{version}", 24, fg, "bold")
            label(
                im,
                1223,
                y + 21,
                turn["text"],
                27,
                NAVY,
                "bold",
                w=500 if self.lang == "zh" else 405,
            )
            label(
                im,
                1849,
                y + 21,
                state if self.lang == "zh" else self.gloss[version - 1],
                23,
                fg,
                "bold",
                align="r",
                w=202,
            )
        if requested < 3:
            label(
                im,
                1145,
                269,
                tr(
                    "相机全景与首帧特写   /   模型选区域，深度测位置",
                    "Camera and detail views   /   Depth locates each region",
                ),
                24,
                SOFT,
                w=720,
            )
        if requested == 1:
            label(
                im,
                1145,
                212,
                tr("读图   →   计划   →   动作", "Vision   →   Plan   →   Moves"),
                23,
                SOFT,
            )
            label(im, 1870, 212, tr("并行复核", "Parallel checks"), 22, SOFT, align="r")

    def lane(self, im, i, now, requested):
        tr = self.tr
        x = 1144
        y = 322 + i * 113
        lane = f"GPU {self.report['cards'][i]}"
        q = next((r for r in reversed(self.sequences[i]) if r["ts"] <= now), None)
        if not q:
            bar(im, x, y, 726, 103, PALE, 8)
            label(im, x + 17, y + 31, lane, 26, SOFT, "bold")
            label(im, x + 17, y + 73, tr("待命", "Ready"), 22, SOFT)
            label(
                im,
                x + 145,
                y + 52,
                tr("复核新画面", "Review new images")
                if i < 2
                else tr("处理新指令", "Handle new requests"),
                25,
                SOFT,
            )
            return False
        stale = q["version"] < requested
        retired = self.retired.get(q["seq"], float("inf")) <= now
        phases = [
            (k, q.get(k)) for k in ("resolve", "vision", "plan", "motion") if q.get(k)
        ]
        running = next(
            (k for k, p in phases if p["compute_ns"] <= now < p["end_ns"]), None
        )
        returned = [(k, p) for k, p in phases if p["ts"] <= now]
        latest = returned[-1] if returned else (None, None)
        kind = running or latest[0]
        if not kind:
            kind = "resolve" if q.get("resolve") else "vision"
        review = q["task"] == "check"
        phase = {
            "resolve": tr("补全", "Resolve"),
            "vision": tr("复核", "Check") if review else tr("读图", "Vision"),
            "plan": tr("计划", "Plan"),
            "motion": tr("动作", "Move"),
        }[kind]
        fg, bg = (
            (AMBER, PEACH)
            if retired
            else (SOFT, PALE)
            if not running
            else (BLUE, SKY)
            if stale
            else (JADE, MINT)
        )
        bar(im, x, y, 726, 103, bg, 8)
        bar(im, x, y, 5, 103, fg, 2)
        label(im, x + 17, y + 31, lane, 25, fg, "bold")
        label(im, x + 17, y + 73, f"v{q['version']}  " + phase, 21, fg, "bold", w=107)
        if kind == "vision":
            im.paste(self.thumbs[q["seq"]], (x + 135, y + 11))
            msg = q["resolve"]["text"] if q.get("resolve") else q["messages"][-1]
            grip = (
                tr("夹持 ", "Holding ") + q["hand"]
                if q["hand"]
                else tr("空爪", "Empty")
            )
            text = f"#{q['step']}   {grip}   " + msg
            left = x + 260
        else:
            left = x + 145
            if kind == "resolve":
                text = "v1–v" + str(q["version"]) + "   " + q["messages"][-1]
            elif kind == "plan":
                text = (
                    q["vision"]["text"]
                    + "   /   "
                    + q["plan"]["prompt"]
                    .split("<|im_end|>")[0]
                    .splitlines()[-1]
                    .removesuffix(" Plan:")
                )
            else:
                text = q["motion"]["prompt"].split("<|im_end|>")[0].splitlines()[-1]
        label(im, left, y + 30, text, 23, NAVY, "normal", w=1849 - left)
        outcome = ""
        if kind == "motion" and running:
            outcome = next(
                (r["line"] for r in reversed(q["lines"]) if r["ts"] <= now), ""
            )
        elif not running and latest[1]:
            outcome = latest[1]["text"].strip()
            if latest[0] == "motion":
                total = len([r for r in q["lines"] if r["line"] != "END"])
                outcome = q["lines"][0]["line"] + tr(
                    f"   ·   共 {total} 个动作", f"   ·   {total} moves"
                )
        if not outcome:
            outcome = (
                tr("推理中", "Running")
                if running
                else tr("准备输入", "Preparing input")
            )
        status = (
            tr("丢弃", "Discarded")
            if retired
            else tr("已被替换", "Superseded")
            if running and stale
            else tr("推理中", "Running")
            if running
            else tr("上一条", "Previous")
            if stale
            else tr("复核一致", "Matches")
            if review and latest[0] == "vision"
            else tr("已返回", "Received")
            if latest[0]
            else ""
        )
        if outcome == status:
            status = ""
        label(im, left, y + 73, "→  " + outcome, 24, fg, "bold", w=1715 - left)
        if status:
            label(im, 1848, y + 73, status, 21, fg, "bold", align="r", w=131)
        return bool(running)

    def frame(self, idx, sim, focus):
        row = self.d["steps"][idx]
        n = row["step"]
        tr = self.tr
        now = row["begin_ns"] if idx else self.origin
        requested = sum(q["received_ns"] <= now for q in self.turns)
        active = row["version"]
        color, _ = self.palettes[active]
        im = self.scene(sim, n, color)
        self.dialogue(im, active, requested)
        count = sum(self.lane(im, i, now, requested) for i in range(4))
        bar(im, 1144, 790, 726, 81, color, 10)
        control = row["control"]
        if control:
            label(im, 1166, 831, f"v{active}   " + control["line"], 36, "white", "code")
            parts = control["line"].split()
            hint = (
                self.active_labels[parts[1]] + "   " + parts[2] + " mm"
                if len(parts) > 1
                else tr("松爪", "Open")
                if parts[0] == "OPEN"
                else tr("闭爪", "Close")
            )
            label(im, 1848, 831, hint, 27, "white", "bold", align="r")
        else:
            label(
                im,
                1166,
                831,
                tr("读取初始画面", "Reading the scene"),
                30,
                "white",
                "bold",
            )
        if count == 4:
            note = tr(
                "两路复核、两路改口，四路调用同时进行",
                "Two reviews and two revisions overlap",
            )
        elif active and requested > active:
            note = tr(
                f"已收到 v{requested}，机械臂仍按 v{active} 运动",
                f"v{requested} received. The arm continues with v{active}.",
            )
        elif active in self.delay:
            step = self.commits[active]["after_step"] + 1
            note = tr(
                f"v{active} 在第 {step} 步接手，距改口 {self.delay[active]} ms",
                f"v{active} took over at step {step}, {self.delay[active]} ms after the edit",
            )
        else:
            note = tr(
                "动作行通过检查后交给仿真控制器",
                "Validated moves are sent to the simulator",
            )
        label(im, 1144, 913, note, 27, color, "bold", w=724)
        if active == 4:
            tail = tr(
                "v3 控制 0 步，交接后只执行 v4",
                "v3 ran for zero steps. Only v4 controls follow.",
            )
        elif count == 4:
            ms = self.report["peak_ns"] / 1e6
            tail = tr(
                f"四路重叠 {ms:.2f} ms，机械臂仍按 v2 运动",
                f"{ms:.2f} ms of overlap. The arm still follows v2.",
            )
        else:
            tail = tr(
                "动作由模型生成。XY 来自初始深度图。",
                "The model writes the moves. Depth supplies XY.",
            )
        label(im, 1144, 963, tail, 24, SOFT, w=722)
        plan = self.plans[active - 1] if active else None
        pair = plan["vision"]["text"].split() if plan else []
        self.footer(im, idx, color, pair, active == 4, focus=focus)
        return im


def render(output, lang):
    v = Fleet(lang)
    d = v.d
    output.mkdir(exist_ok=False, parents=True)
    full = list(schedule(d))
    short = dict(schedule(d, True))
    suffix = ("-en" if lang == "en" else "") + ".mp4"
    paths = [output / ("camera-" + name + suffix) for name in ("fleet", "focus")]
    main, focus = map(Movie, paths)
    try:
        with av.open(str(MEDIA / d["video"])) as src:
            for f, (idx, t) in zip(src.decode(video=0), full, strict=True):
                require(f.pts * f.time_base * 1000 == t, "Source video clock")
                raw = f.to_image()
                im = v.frame(idx, raw, False)
                n = d["steps"][idx]["step"]
                if n in v.keyframes:
                    im.save(output / f"{n}.png", compress_level=1)
                main.put(im, t)
                if idx in short:
                    focus.put(v.frame(idx, raw, True), short[idx])
    finally:
        main.close()
        focus.close()
    for p, times in zip(paths, (d["times"], list(short.values())), strict=True):
        with av.open(str(p)) as src:
            require(not src.streams.audio, "Unexpected audio in silent recording")
            require(
                [f.pts * f.time_base * 1000 for f in src.decode(video=0)] == times,
                "Film timing mismatch",
            )
        print(p.name, len(times), times[-1], sha256(p.read_bytes()).hexdigest())


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("output", type=Path)
    args.add_argument("--lang", choices=["en", "zh"], default="zh")
    q = args.parse_args()
    render(q.output, q.lang)


if __name__ == "__main__":
    main()
