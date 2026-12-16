"""A silent real-time side-by-side view of the second edit on one 9B replica.

A single source frame and the matching control log row are used for every PTS.
Keep the observed commands in Chinese in both languages. The English edition
adds short translations next to them, outside the model input.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path

import av
from PIL import Image

from streamrua.camera.audit import load_public, require, streams
from tools.camera_film import (
    ROOT,
    MEDIA,
    NAVY,
    SOFT,
    PAPER,
    EDGE,
    BLUE,
    SKY,
    JADE,
    MINT,
)
from tools.inside.render import Movie, label, bar

AMBER = "#9c4519"
PEACH = "#ffebdb"
PALE = "#edf2f2"
DATA = ROOT / "docs/data/camera"


def validate(d):
    jobs, commits = streams(d, strict=True)
    require(
        d["summary"]["passed"] and d["config"]["clock"] == "wall",
        "Expected a completed wall-clock run",
    )
    require(
        d["times"][-1] == 14341 and len(d["times"]) == len(d["steps"]) == 276,
        "Changed clock",
    )
    require(
        list(commits) == [13, 169]
        and [c["version"] for c in commits.values()] == [1, 3],
        "Handover changed",
    )
    plans = [q for q in jobs.values() if q["task"] == "plan"]
    require(
        [q["step"] for q in plans] == [12, 146, 156]
        and [q["vision"]["text"] for q in plans] == ["G A", "D A", "G G"],
        "Unexpected visual choices",
    )
    require(
        plans[1]["motion"]["cut"]
        and len(plans[1]["lines"]) == 1
        and plans[1]["lines"][0]["line"] == "MOVE G 270"
        and plans[2]["lines"][0]["line"] == "MOVE G 278",
        "Unexpected superseded call",
    )
    require(
        plans[2]["messages"]
        == ["把橙汁放进篮子里。", "换成牛奶。", "先把手里的放回原处。"],
        "Translations changed",
    )
    require(
        all(
            q["vision"]["text"] == plans[q["version"] - 1]["vision"]["text"]
            for q in jobs.values()
        ),
        "Visual check disagreed",
    )
    return plans, jobs


class View:
    code = "rapid"
    title = "camera-live"
    keyframes = (12, 62, 140, 148, 155, 157, 159, 165, 169, 204, 265, 287)

    def __init__(self, lang):
        self.lang = lang
        self.d = load_public(self.code)
        self.plans, self.jobs = self.validate(self.d)
        self.turns = [e for e in self.d["events"] if e["event"] == "request"]
        self.origin = self.turns[0]["received_ns"]
        self.review = [r for r in self.d["events"] if r["event"] == "check"]
        self.frames = {}
        self.book = self.d["regions"]["book"]
        self.active_labels = {
            "G": self.tr("橙汁", "juice"),
            "D": self.tr("牛奶", "milk"),
            "A": self.tr("篮子", "basket"),
        }
        for seq, q in self.jobs.items():
            pic = Image.open(DATA / self.code / f"{seq}.webp").convert("RGB")
            require(
                sha256(pic.tobytes()).hexdigest() == q["rgb"], "Source image checksum"
            )
            self.frames[seq] = pic
        self.tiles = {}
        for i, k in enumerate(self.book):
            x, y = (i % 4) * 160 + 40, 485 + 128 * (i // 4)
            self.tiles[k] = self.frames[1].crop((x, y, x + 118, y + 118))
        self.commits = {
            e["version"]: e for e in self.d["events"] if e["event"] == "commit"
        }
        self.configure()

    validate = staticmethod(validate)

    def configure(self):
        self.summary = next(
            e for e in self.d["events"] if e["event"] == "commit" and e["version"] == 3
        )
        self.discard = next(
            e for e in self.d["events"] if e["event"] == "discard" and e["version"] == 2
        )
        self.delay = round((self.summary["ts"] - self.turns[2]["received_ns"]) / 1e6)

    def tr(self, zh, en):
        return zh if self.lang == "zh" else en

    def scene(self, sim, n, color):
        tr = self.tr
        last = self.d["steps"][-1]["step"]
        im = Image.new("RGB", (1920, 1080), PAPER)
        bar(im, 48, 33, 8, 43, color, 4)
        label(im, 75, 54, "Skydive StreamRUA", 37, NAVY, "bold")
        label(im, 477, 55, "LIBERO   /   MuJoCo", 27, SOFT)
        label(
            im,
            1088,
            55,
            tr(f"第 {n} 步   /   {last}", f"Step {n}   /   {last}"),
            26,
            NAVY,
            "normal",
            align="r",
        )
        label(im, 1144, 55, "Fast-RUA-9B-SFT", 33, NAVY, "bold")
        label(
            im,
            1870,
            56,
            str(len(self.d["config"]["replicas"])) + " × RTX 4090",
            27,
            SOFT,
            align="r",
        )
        bar(im, 48, 96, 1822, 2, EDGE)
        im.paste(sim.resize((1040, 780), Image.Resampling.LANCZOS), (48, 119))
        return im

    def command(self, im, row, color):
        active = row["version"]
        tr = self.tr
        # Commands visible in this panel come from the actual env.step source.
        cmd = row["control"]
        bar(im, 1144, 754, 726, 85, color if active else NAVY, 10)
        if cmd:
            label(
                im,
                1167,
                796,
                "v" + str(active) + "    " + cmd["line"],
                34,
                "white",
                "code",
            )
            if cmd["line"].startswith("MOVE"):
                _, key, height = cmd["line"].split()
                hint = self.active_labels[key] + "   " + height + " mm"
            else:
                hint = {
                    "CLOSE": tr("闭爪", "Close fingers"),
                    "OPEN": tr("松爪", "Release"),
                }[cmd["line"]]
            label(im, 1847, 796, hint, 27, "white", "bold", align="r", w=300)
        else:
            label(
                im,
                1167,
                796,
                tr("读取初始画面", "Reading the first frame"),
                31,
                "white",
                "bold",
            )

    def footer(self, im, idx, color, pair, green, *, focus=False):
        d = self.d
        tr = self.tr
        label(im, 48, 955, tr("首帧特写", "Crops"), 25, SOFT)
        for i, k in enumerate(self.book):
            x = 179 + i * 131
            hit = k in pair
            if hit:
                bar(im, x, 910, 123, 88, MINT if green else SKY, 9)
            label(im, x + 23, 952, k, 29, color if hit else SOFT, "bold", align="c")
            im.paste(
                self.tiles[k].resize((73, 73), Image.Resampling.LANCZOS), (x + 43, 917)
            )
        bar(im, 48, 1014, 1822, 2, EDGE)
        caption = (
            tr("决策定格   /   原始时间", "Holds   /   Source clock")
            if focus
            else tr("仿真实速   /   无剪切", "Wall time   /   Uncut")
        )
        label(im, 48, 1045, caption, 25, SOFT)
        elapsed = d["times"][idx]
        bar(im, 420, 1040, 1120, 8, EDGE, 4)
        if idx:
            bar(im, 420, 1040, round(1120 * elapsed / d["times"][-1]), 8, color, 4)
        label(
            im,
            1870,
            1044,
            f"{elapsed / 1000:.2f}  /  {d['times'][-1] / 1000:.2f} s",
            26,
            NAVY,
            "bold",
            align="r",
        )

    def frame(self, idx, sim):
        d = self.d
        tr = self.tr
        row = d["steps"][idx]
        n = row["step"]
        now = row["begin_ns"] if idx else self.origin
        active = row["version"]
        current = sum(r["received_ns"] <= now for r in self.turns)
        latest = self.plans[current - 1]
        review = next(
            (
                q
                for q in reversed(self.review)
                if q["ts"] <= now and self.jobs[q["seq"]]["version"] == current
            ),
            None,
        )
        shown_job = self.jobs[review["seq"]] if review else latest
        old = active < current
        color, tint = (JADE, MINT) if active == 3 else (BLUE, SKY)
        im = self.scene(sim, n, color)
        # Current input, with every correction remaining legible until the end.
        label(im, 1144, 143, tr("用户指令", "User instructions"), 30, NAVY, "bold")
        label(
            im,
            1870,
            144,
            tr("相机全景、特写与对话", "Scene, crops and dialogue"),
            24,
            SOFT,
            align="r",
        )
        for i, r in enumerate(self.turns[:current]):
            v = i + 1
            y = 174 + i * 76
            fg, bg = (
                (color, tint)
                if v == active
                else (AMBER, PEACH)
                if v == current
                else (SOFT, PALE)
            )
            if v == 2 and current == 3:
                fg, bg = AMBER, PEACH
            bar(im, 1144, y, 726, 66, bg, 9)
            bar(im, 1144, y, 5, 66, fg, 2)
            label(im, 1165, y + 33, f"v{v}", 26, fg, "bold")
            label(im, 1220, y + 33, r["text"], 32, NAVY, "bold", w=401)
            state = (
                tr("执行中", "Active")
                if v == active
                else tr("处理中", "Pending")
                if v == current
                else tr("已交接", "Retired")
            )
            if v == 2 and current == 3:
                state = tr("未执行", "Not applied")
            if self.lang == "en":
                label(
                    im,
                    1847,
                    y + 19,
                    ["Juice to basket", "Switch to milk", "Put it back"][i],
                    21,
                    fg,
                    align="r",
                )
                label(im, 1847, y + 46, state, 21, fg, "bold", align="r")
            else:
                label(im, 1847, y + 33, state, 25, fg, "bold", align="r")
        if current == 1:
            label(
                im,
                1146,
                286,
                tr("传给模型的夹爪状态", "Gripper state in the request"),
                26,
                SOFT,
            )
            grip = shown_job["vision"]["prompt"].split("Gripper: ")[-1].splitlines()[0]
            label(im, 1868, 286, "Gripper: " + grip, 25, BLUE, "mono", align="r", w=353)
        if current < 3:
            who = next((q for q in reversed(self.review) if q["ts"] <= now), None)
            note = (
                tr(
                    "第 " + str(self.jobs[who["seq"]]["step"]) + " 步复核",
                    f"Check · step {self.jobs[who['seq']]['step']}",
                )
                if who
                else tr("相机输入", "Camera input")
            )
            label(im, 1146, 357, note, 26, SOFT)
            label(
                im,
                1868,
                357,
                who["goal"] + tr("    与当前目标一致", "    Same selection")
                if who
                else tr("全景  +  7 个初始特写", "Scene  +  7 initial crops"),
                26,
                BLUE,
                "bold",
                align="r",
            )
        # Never reveal the next answer before its receipt on the control thread.
        shown = latest["vision"]["ts"] <= now
        which = shown_job["seq"]
        if latest["ts"] > now:
            which = self.plans[current - 2]["seq"]
        bar(im, 1144, 418, 726, 2, EDGE)
        header = (
            tr("新画面复核   /   结果一致", "Review   /   Same answer")
            if review
            else tr("看图选择", "Visual decision")
        )
        label(im, 1144, 457, header, 30, NAVY, "bold")
        label(
            im,
            1870,
            458,
            tr(
                "第 " + str(self.jobs[which]["step"]) + " 步输入",
                f"Input at step {self.jobs[which]['step']}",
            ),
            24,
            SOFT,
            align="r",
        )
        im.paste(
            self.frames[which]
            .crop((0, 0, 640, 480))
            .resize((212, 159), Image.Resampling.LANCZOS),
            (1144, 490),
        )
        if shown:
            a, b = shown_job["vision"]["text"].split()
            for pos, key in enumerate((a, b)):
                x = 1383 + 250 * pos
                bar(im, x, 490, 236, 159, MINT if current == 3 else SKY, 9)
                im.paste(
                    self.tiles[key].resize((79, 79), Image.Resampling.LANCZOS),
                    (x + 16, 506),
                )
                label(
                    im,
                    x + 154,
                    545,
                    key,
                    50,
                    JADE if current == 3 else BLUE,
                    "bold",
                    align="c",
                )
                word = self.active_labels[key]
                if pos == 1 and a == b:
                    word = tr("原位", "original spot")
                label(im, x + 16, 617, word, 28, NAVY, "bold", w=202)
        else:
            label(
                im,
                1400,
                548,
                tr("等待新回答", "Awaiting the new decision"),
                29,
                AMBER,
                "bold",
                w=455,
            )
            if active:
                label(
                    im,
                    1400,
                    600,
                    tr("机械臂继续执行 v1", "Arm still follows v1"),
                    25,
                    SOFT,
                )
        bar(im, 1144, 678, 726, 2, EDGE)
        label(
            im, 1144, 717, tr("动作输入节选", "Motion prompt excerpt"), 27, NAVY, "bold"
        )
        if shown:
            brief = latest["motion"]["prompt"].split("<|im_end|>")[0].splitlines()[-1]
            label(
                im,
                1870,
                718,
                brief,
                25,
                JADE if current == 3 else BLUE,
                "mono",
                align="r",
                w=397,
            )
        else:
            label(im, 1870, 718, tr("等待读图", "Pending"), 25, SOFT, align="r")
        self.command(im, row, color)
        if self.discard["ts"] <= now:
            prefix = self.plans[1]["lines"][0]["line"]
            detail = tr(
                "v2 只生成一行 " + prefix + "，没有执行。",
                "v2 stopped after " + prefix + ". No steps applied.",
            )
            label(im, 1145, 886, detail, 27, AMBER, "bold", w=721)
        else:
            label(
                im,
                1145,
                886,
                tr(
                    "模型选择区域和高度，控制器跟踪动作。",
                    "The model selects a region and height. The controller tracks it.",
                ),
                26,
                SOFT,
                w=722,
            )
        if active == 3:
            summary = tr(
                f"第 169 步接手，距第二次改口 {self.delay} ms",
                f"Step 169  ·  {self.delay} ms after the last edit",
            )
        elif active and old:
            summary = tr(
                "沿已批准的轨迹移动，等待新动作",
                "Following the approved path during inference",
            )
        else:
            summary = tr(
                "首帧深度提供平面位置，字母由模型选择",
                "Depth locates each region. The model picks the letter.",
            )
        label(im, 1146, 958, summary, 29, color, "bold", w=720)
        self.footer(
            im,
            idx,
            color,
            shown_job["vision"]["text"].split() if shown else [],
            current == 3,
        )
        return im


class OrderView(View):
    code = "order"
    title = "camera-dialogue"
    keyframes = (
        12,
        65,
        148,
        156,
        165,
        244,
        275,
        287,
        407,
        415,
        417,
        420,
        425,
        429,
        432,
        436,
        475,
        685,
        783,
    )

    @staticmethod
    def validate(d):
        jobs, commits = streams(d, strict=True)
        plans = [q for q in jobs.values() if q["task"] == "plan"]
        require(
            d["summary"]["passed"]
            and d["config"]["clock"] == "wall"
            and d["times"][-1] == 39541
            and len(d["times"]) == len(d["steps"]) == 772,
            "Dialogue clock",
        )
        require(
            list(commits) == [13, 165, 436]
            and [c["version"] for c in commits.values()] == [1, 2, 4],
            "Changed order transfers",
        )
        require(
            plans[-1]["messages"]
            == [
                "把橙汁放进篮子里。",
                "换成牛奶。",
                "先把手里的放回原处。",
                "还是把最开始要的那盒放进篮子里。",
            ],
            "Check English translations",
        )
        require(
            plans[-1]["resolve"]["text"] == "把橙汁放进篮子里。"
            and plans[-1]["plan"]["text"] == "BACK D, SEND G A"
            and plans[2]["vision"]["late"],
            "Expected a return to the first order",
        )
        (bad,) = [q for q in d["events"] if q["event"] == "check" and not q["agree"]]
        require(
            bad["step"] == 243
            and bad["expected"] == "D A"
            and bad["goal"] == "G A"
            and d["steps"][240 - 12]["control"]["line"] == "OPEN",
            "Review timing",
        )
        return plans, jobs

    def configure(self):
        self.change = {
            v: round(
                (
                    self.d["steps"][c["after_step"] + 1 - 12]["begin_ns"]
                    - self.turns[v - 1]["received_ns"]
                )
                / 1e6
            )
            for v, c in self.commits.items()
        }
        self.colors = {
            0: (NAVY, PALE),
            1: (BLUE, SKY),
            2: ("#674794", "#f1ebfa"),
            4: (JADE, MINT),
        }
        self.gloss = [
            "Juice to basket",
            "Switch to milk",
            "Put it back",
            "Deliver the first one",
        ]
        self.resolved = {
            "把橙汁放进篮子里。": "Put the juice in the basket.",
            "把牛奶放进篮子里。": "Put the milk in the basket.",
            "把牛奶放回原处。": "Return the milk.",
        }

    def frame(self, idx, sim):
        row = self.d["steps"][idx]
        now = row["begin_ns"] if idx else self.origin
        active = row["version"]
        current = sum(r["received_ns"] <= now for r in self.turns)
        latest = self.plans[current - 1]
        tr = self.tr
        color, tint = self.colors[active]
        im = self.scene(sim, row["step"], color)
        label(im, 1144, 140, tr("对话", "Requests"), 30, NAVY, "bold")
        label(
            im,
            1870,
            141,
            tr("用户文字   /   按收到顺序", "Text in order of arrival"),
            24,
            SOFT,
            align="r",
        )
        for v, r in enumerate(self.turns[:current], 1):
            y = 168 + 64 * (v - 1)
            fg, bg = (
                (color, tint)
                if v == active
                else (AMBER, PEACH)
                if v == current
                else (SOFT, PALE)
            )
            state = (
                tr("执行中", "Active")
                if v == active
                else tr("处理中", "Pending")
                if v == current
                else tr("已交接", "Retired")
            )
            if v == 3 and current > 3:
                state = tr("未执行", "Skipped")
                fg, bg = AMBER, PEACH
            bar(im, 1144, y, 726, 56, bg, 7)
            bar(im, 1144, y, 5, 56, fg, 2)
            label(im, 1163, y + 28, "v" + str(v), 25, fg, "bold")
            label(
                im,
                1219,
                y + 28,
                r["text"],
                29,
                NAVY,
                "bold",
                w=507 if self.lang == "zh" else 418,
            )
            if self.lang == "en":
                label(im, 1847, y + 15, self.gloss[v - 1], 20, fg, align="r")
                label(im, 1847, y + 41, state, 20, fg, "bold", align="r")
            else:
                label(im, 1847, y + 28, state, 24, fg, "bold", align="r")
        # Keep the original input visible while the first order is active.
        if current < 3:
            label(
                im,
                1144,
                342,
                tr("模型收到的夹爪状态", "Gripper in the request"),
                25,
                SOFT,
            )
            grip = latest["vision"]["prompt"].split("Gripper: ")[-1].splitlines()[0]
            label(
                im, 1870, 342, "Gripper: " + grip, 25, color, "mono", align="r", w=394
            )
            label(
                im,
                1144,
                390,
                tr(
                    "首帧深度定位，模型从图片选字母",
                    "Depth locates the patches. The model chooses the letters.",
                ),
                25,
                SOFT,
                w=723,
            )
        bar(im, 1144, 436, 726, 2, EDGE)
        resolve = latest.get("resolve")
        if resolve and resolve["ts"] <= now:
            label(im, 1144, 474, tr("9B 补全", "9B resolves"), 26, NAVY, "bold")
            text = resolve["text"]
            label(
                im,
                1870,
                474,
                tr(text, self.resolved[text]),
                29,
                color,
                "bold",
                align="r",
                w=518,
            )
        elif current == 1:
            label(
                im, 1144, 474, tr("9B 看图选择", "9B reads the image"), 26, NAVY, "bold"
            )
            label(
                im,
                1870,
                474,
                tr("物品   /   目的地", "Item   /   Destination"),
                25,
                SOFT,
                align="r",
            )
        else:
            label(
                im,
                1144,
                474,
                tr("9B 正在结合前文补全指令", "9B is resolving the reference"),
                27,
                AMBER,
                "bold",
            )
        # Show the image for the current decision, never a newer review in its place.
        shown = latest["vision"]["ts"] <= now
        pair = latest["vision"]["text"].split() if shown else []
        if latest["ts"] <= now:
            im.paste(
                self.frames[latest["seq"]]
                .crop((0, 0, 640, 480))
                .resize((188, 141), Image.Resampling.LANCZOS),
                (1144, 508),
            )
        else:
            bar(im, 1144, 508, 188, 141, PALE, 7)
            label(im, 1238, 578, tr("排队中", "Queued"), 22, SOFT, align="c")
        if shown:
            for i, key in enumerate(pair):
                x = 1352 + 266 * i
                bar(im, x, 508, 252, 141, tint if active == current else PEACH, 8)
                im.paste(
                    self.tiles[key].resize((76, 76), Image.Resampling.LANCZOS),
                    (x + 17, 518),
                )
                label(
                    im,
                    x + 157,
                    556,
                    key,
                    48,
                    color if active == current else AMBER,
                    "bold",
                    align="c",
                )
                role = tr("选取", "Pick") if not i else tr("送至", "To")
                label(
                    im,
                    x + 16,
                    622,
                    role + "   " + self.active_labels[key],
                    26,
                    NAVY,
                    "bold",
                    w=214,
                )
        else:
            label(
                im,
                1365,
                560,
                tr("等待读图结果", "Reading the new image"),
                28,
                AMBER,
                "bold",
            )
            if active:
                label(
                    im,
                    1365,
                    608,
                    tr(
                        "机械臂仍按 v" + str(active) + " 运动",
                        "Arm still follows v" + str(active),
                    ),
                    25,
                    SOFT,
                )
        label(im, 1145, 701, tr("搬运计划", "Transfer plan"), 27, NAVY, "bold")
        p = latest.get("plan")
        plan = p["text"] if p and p["ts"] <= now else "…"
        label(
            im,
            1870,
            701,
            plan,
            29,
            color if active == current else AMBER,
            "code",
            align="r",
            w=464,
        )
        self.command(im, row, color)
        review = next(
            (
                r
                for r in reversed(self.review)
                if r["ts"] <= now and self.jobs[r["seq"]]["version"] == active
            ),
            None,
        )
        if review:
            q = self.jobs[review["seq"]]
            step = q["step"]
            match = review["agree"]
            col = color if match else AMBER
            label(
                im,
                1145,
                885,
                tr(f"复核   /   第 {step} 步画面", f"Review   /   Frame {step}"),
                25,
                NAVY,
                "bold",
                w=321,
            )
            state = (
                tr("与计划一致", "Matches")
                if match
                else tr("计划为 " + review["expected"], "Plan " + review["expected"])
            )
            label(
                im,
                1870,
                885,
                review["goal"] + "    " + state,
                26,
                col,
                "bold",
                align="r",
                w=390,
            )
        else:
            label(
                im,
                1145,
                885,
                tr(
                    "复核时，模型会重新看一张新画面。",
                    "A fresh view goes to the model for the next check.",
                ),
                25,
                SOFT,
                w=717,
            )
        if active != current and active:
            summary = tr(
                "新指令正在推理，沿当前轨迹移动",
                "Following the current path while the model works",
            )
        elif review and not review["agree"]:
            summary = tr(
                "复核有分歧。松爪已在第 240 步开始。",
                "Review differs. Release began at step 240.",
            )
            color = AMBER
        elif active in (2, 4):
            step = self.commits[active]["after_step"] + 1
            delay = self.change[active]
            summary = tr(
                f"v{active} 在第 {step} 步接手，距改口 {delay} ms",
                f"v{active} took over at step {step}  /  {delay} ms after edit",
            )
        else:
            summary = tr(
                "MOVE 指定区域和高度，单位为毫米",
                "MOVE gives the region and height in millimetres",
            )
        label(im, 1145, 956, summary, 27, color, "bold", w=722)
        self.footer(im, idx, color, pair, active == 4)
        return im


def render(output, lang, code="rapid"):
    view = (OrderView if code == "order" else View)(lang)
    d = view.d
    output.mkdir(parents=True, exist_ok=False)
    dst = output / (view.title + (".mp4" if lang == "zh" else "-en.mp4"))
    film = Movie(dst)
    try:
        with av.open(str(MEDIA / d["video"])) as src:
            for idx, (frame, t) in enumerate(
                zip(src.decode(video=0), d["times"], strict=True)
            ):
                require(frame.pts * frame.time_base * 1000 == t, "Source PTS")
                im = view.frame(idx, frame.to_image())
                n = d["steps"][idx]["step"]
                if n in view.keyframes:
                    im.save(output / f"{n}.png", compress_level=2)
                film.put(im, t)
    finally:
        film.close()
    with av.open(str(dst)) as video:
        require(not video.streams.audio, "Unexpected narration")
        require(
            [f.pts * f.time_base * 1000 for f in video.decode(video=0)] == d["times"],
            "Mismatched real-time film",
        )
    print(
        dst.name, sha256(dst.read_bytes()).hexdigest(), len(d["times"]), d["times"][-1]
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--lang", choices=["en", "zh"], default="zh")
    p.add_argument("--case", choices=("rapid", "order"), default="rapid")
    q = p.parse_args()
    render(q.output, q.lang, q.case)


if __name__ == "__main__":
    main()
