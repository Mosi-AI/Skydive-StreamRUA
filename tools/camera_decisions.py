"""Silent decision replay: camera, four recorded I/O pairs and a live pipeline.

The table shows the variable parts of the actual prompts. The fixed examples
and the complete image are available from the same frame in the web player.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path

import av
from PIL import Image
from streamrua.camera.audit import require
from tools.camera_fleet import Fleet
from tools.camera_live import (
    BLUE,
    JADE,
    MEDIA,
    MINT,
    NAVY,
    SKY,
    SOFT,
    Movie,
    bar,
    label,
)
from tools.decision_clock import CUES, verify
from tools.inside.render import disk

PAPER = "#fbfcfa"
GHOST = "#edf1f2"
HAIR = "#d1dada"
WARM = "#fae9d4"
AMBER = "#9b480c"
HONEY = "#ffd291"
FADE = "#52616d"
SLATE = "#c1d0da"
WHITE = "#ffffff"
TEAL = "#88edd5"
DARK = "#102a38"
COOL = "#adccff"


class Decisions(Fleet):
    def configure(self):
        super().configure()
        self.data = verify(self.d)
        self.checks = {
            r["seq"]: r["ts"]
            for r in self.d["events"]
            if r["event"] == "check" and r["agree"]
        }
        self.thumbs = {
            seq: im.crop((0, 0, 640, 480)).resize((148, 111), Image.Resampling.LANCZOS)
            for seq, im in self.frames.items()
        }
        self.small = {
            k: img.resize((86, 86), Image.Resampling.LANCZOS)
            for k, img in self.tiles.items()
        }
        self.goals = {2: self.jobs[5], 3: self.jobs[14], 4: self.jobs[15]}
        self.motion_goals = {2: "D A", 3: "D D", 4: "G A"}
        self.swap = next(s["begin_ns"] for s in self.d["steps"] if s["version"] == 4)
        require(
            [r["text"] for r in self.turns]
            == [
                "把橙汁放进篮子里。",
                "换成牛奶。",
                "先把手里的放回原处。",
                "还是把最开始要的那盒放进篮子里。",
            ],
            "Unexpected words",
        )
        require(self.jobs[14]["plan"]["text"] == "BACK D", "Unexpected third reply")

    def moment(self, f):
        s = f["step"]
        tr = self.tr
        if s < 407:
            return tr(
                "牛奶正向篮子移动，两张卡复核目标", "Two GPUs check the milk delivery"
            )
        if s < 410:
            return tr(
                "GPU 6 收到第三句话，机械臂继续送牛奶",
                "GPU 6 gets v3. The arm keeps moving.",
            )
        if s < 413:
            return tr("再次改口，GPU 7 收到全部四句话", "GPU 7 gets all four messages")
        if s < 415:
            return tr(
                "三张卡在读图，GPU 7 在读对话",
                "Three image calls and one text call overlap",
            )
        if s < 416:
            return tr(
                "GPU 7 读完对话，认出那盒是橙汁",
                "GPU 7 resolves “the first one” to juice",
            )
        if s < 419:
            return tr(
                "两次复核都选了牛奶，版本过期，丢弃",
                "Both reviews picked milk for an old request",
            )
        if s < 421:
            return tr(
                "补全的指令配上相机图，D 代表牛奶",
                "GPU 7 sees the new order and the image",
            )
        if s < 425:
            return tr(
                "GPU 7 选出 G 和 A，即橙汁和篮子",
                "GPU 7 picks G for juice and A for basket",
            )
        if s < 427:
            return tr(
                "GPU 7 决定先放回牛奶，再去拿橙汁",
                "GPU 7 plans to return milk before taking juice",
            )
        if f["arm"] == 2:
            if f["phase"] == 4:
                return tr(
                    "计划交给同一个模型，逐行生成动作",
                    "The same replica turns the plan into moves",
                )
            return tr(
                "新动作首行已到，机械臂仍按 v2 运动",
                "First v4 line received. The arm still follows v2.",
            )
        if s < 430:
            return tr(
                "v4 校验通过，从当前位姿和速度接手",
                "v4 takes over from the current pose and velocity",
            )
        if s < 458:
            return tr(
                "GPU 6 的旧动作被丢弃，v3 执行了 0 步",
                "GPU 6’s old actions are discarded. No v3 steps.",
            )
        if s < 461:
            return tr(
                "GPU 4 复核新画面，仍选橙汁和篮子",
                "GPU 4 confirms G and A on a new frame",
            )
        if s < 535:
            return tr("牛奶回到原处", "Returning the milk")
        if s < 664:
            return tr("转向橙汁并抓取", "Reach for the juice and grasp it")
        if s < 744:
            return tr("将橙汁送到篮子里", "Carry the juice to the basket")
        return tr(
            "橙汁已放进篮子，牛奶留在原处", "Juice in the basket. Milk back in place."
        )

    def left(self, im, sim, f):
        tr = self.tr
        im.paste(sim.resize((800, 600), Image.Resampling.LANCZOS), (0, 0))
        bar(im, 0, 600, 800, 248, DARK)
        label(im, 27, 638, self.moment(f), 34, WHITE, "bold", w=747)
        for vi, turn in enumerate(self.turns[: f["version"]], 1):
            y = 689 + (vi - 1) * 42
            pending = vi == f["version"] and f["arm"] != vi
            c = (
                (TEAL if vi == 4 else COOL)
                if vi == f["arm"]
                else HONEY
                if pending
                else SLATE
            )
            mark = (
                tr("执行中", "Active")
                if vi == f["arm"]
                else tr("新指令", "New")
                if pending
                else tr("未接手", "Skipped")
                if vi == 3
                else tr("已交接", "Retired")
            )
            if vi == f["arm"] or pending:
                bar(im, 0, y - 16, 7, 33, c, 2)
            label(im, 29, y, f"v{vi}", 25, c, "bold")
            label(
                im,
                84,
                y,
                turn["text"],
                29,
                c,
                "bold",
                w=566 if self.lang == "zh" else 390,
            )
            label(
                im,
                770,
                y,
                mark if self.lang == "zh" else self.gloss[vi - 1],
                24,
                c,
                "bold",
                align="r",
                w=270,
            )

    def lane(self, im, f, i, p):
        y = 65 + i * 155
        x = 800
        tr = self.tr
        q = self.jobs[p["seq"]] if p else None
        idle = not q
        old = p and q["version"] < f["version"]
        discarded = p and p["discarded"]
        seen = p and self.checks.get(q["seq"], 10**16) <= f["ns"]
        if idle or discarded or old and not p["running"]:
            fg, bg = FADE, GHOST
        elif old or q["version"] == 2:
            fg, bg = BLUE, SKY
        elif q["version"] == f["arm"]:
            fg, bg = JADE, MINT
        else:
            fg, bg = AMBER, WARM
        bar(im, x, y, 1120, 154, bg)
        bar(im, x, y, 7, 154, fg)
        label(im, 869, y + 41, str(self.report["cards"][i]), 41, fg, "bold", align="c")
        if idle:
            label(im, 869, y + 100, tr("待命", "Ready"), 24, fg, "bold", align="c")
            label(
                im,
                955,
                y + 78,
                tr(
                    "等待下一帧复核" if i < 2 else "等待新指令",
                    "Ready for a new image" if i < 2 else "Ready for another request",
                ),
                27,
                fg,
            )
            return
        stage = p["stage"]
        check = q["task"] == "check"
        ver = q["version"]
        what = {
            "resolve": tr("补全指令", "Resolve"),
            "vision": tr("复核目标", "Review") if check else tr("看图选择", "Vision"),
            "plan": tr("制定计划", "Plan"),
            "motion": tr("写动作", "Moves"),
        }[stage]
        label(im, 869, y + 88, what, 24, fg, "bold", align="c", w=109)
        label(im, 869, y + 126, "v" + str(ver), 25, fg, "bold", align="c")
        bar(im, 936, y + 19, 1, 115, HAIR)
        bar(im, 1519, y + 19, 1, 115, HAIR)
        inp = 957
        out = 1543
        if stage == "resolve":
            label(
                im,
                inp,
                y + 44,
                tr(
                    f"左侧对话  v1 至 v{ver}   ·   纯文字",
                    f"Messages v1 to v{ver}   ·   text only",
                ),
                26,
                SOFT,
                "bold",
                w=542,
            )
            label(im, inp, y + 102, q["messages"][-1], 32, NAVY, "bold", w=539)
        elif stage == "vision":
            im.paste(self.thumbs[q["seq"]], (inp, y + 21))
            grip = q["vision"]["prompt"].split("Gripper: ")[-1].splitlines()[0]
            label(
                im,
                1125,
                y + 37,
                tr(
                    f"第 {q['step']} 步   +   下方特写",
                    f"Frame {q['step']}   +   crops below",
                ),
                24,
                SOFT,
                w=374,
            )
            label(im, 1125, y + 78, "Gripper: " + grip, 24, SOFT, "bold", w=376)
            label(im, 1125, y + 119, q["resolve"]["text"], 29, NAVY, "bold", w=378)
        elif stage == "plan":
            prompt = q["plan"]["prompt"].split("<|im_end|>")[0].splitlines()[-1]
            label(
                im,
                inp,
                y + 45,
                tr("手里拿着 D   ·   读图结果  ", "Holding D   ·   Visual choice  ")
                + q["vision"]["text"],
                26,
                SOFT,
                "bold",
                w=540,
            )
            label(im, inp, y + 102, prompt, 28, NAVY, "bold", w=540)
        else:
            prompt = q["motion"]["prompt"].split("<|im_end|>")[0].splitlines()[-1]
            label(
                im,
                inp,
                y + 45,
                tr("夹持状态 + 模型刚生成的计划", "Grip + plan from this replica")
                if q["seq"] != 5
                else tr(
                    "v2 生成动作时的夹持状态和计划",
                    "Grip and plan when v2 was generated",
                ),
                26,
                SOFT,
                "bold",
                w=540,
            )
            label(im, inp, y + 102, prompt, 28, NAVY, "bold", w=541)
        if not p["answered"]:
            state = (
                tr("生成中", "Generating")
                if p["running"]
                else tr("已收到输入", "Input received")
            )
            hint = (
                tr("判断指代和目的地", "Resolve the order")
                if stage == "resolve"
                else tr("选择物品、目的地", "Item and destination")
                if stage == "vision"
                else tr("等待第一行动作", "Waiting for the first move")
            )
            label(im, out, y + 49, state, 29, fg, "bold", w=352)
            label(im, out, y + 104, hint, 25, SOFT, w=354)
            return
        if stage == "resolve":
            text = q["resolve"]["text"]
            hint = {
                2: tr("沿用篮子作为终点", "Milk to basket"),
                3: tr("手里拿的是牛奶", "Put the milk back"),
                4: tr("最早提到的是橙汁", "Juice to basket"),
            }[ver]
        elif stage == "vision":
            text = q["vision"]["text"]
            hint = {
                "D A": tr("牛奶送到篮子", "Milk to basket"),
                "D D": tr("牛奶放回原处", "Return milk"),
                "G A": tr("橙汁送到篮子", "Juice to basket"),
            }[text]
        elif stage == "plan":
            text = q["plan"]["text"]
            hint = (
                tr("放回牛奶，再送橙汁", "Return milk, then take juice")
                if ver == 4
                else tr("只放回牛奶", "Return milk only")
            )
        else:
            source = q["lines"][: p["lines"]]
            # For the active order show the move actually being executed.
            # The superseded order keeps its first line for comparison.
            text = f["move"] if f["arm"] == ver else source[0]["line"]
            require(text in [z["line"] for z in source], "Premature move")
            hint = (
                tr("首行已到，等待校验", "First line ready for checks")
                if ver == 4 and f["arm"] != ver
                else tr("第一行   ·   未执行", "First line, never used")
                if ver == 3
                else self.action(text)
            )
        if discarded:
            status = tr("版本过期，已丢弃", "Stale reply discarded")
        elif seen:
            status = tr("与现行目标一致", "Confirmed")
        elif stage == "motion" and f["arm"] == ver:
            status = (
                tr("模型选区域和高度", "ID and height from model")
                if text.startswith("MOVE ")
                else tr("机械臂正在执行", "Controlling the arm")
            )
        elif old:
            status = tr("已被更新的指令替代", "Superseded")
        elif stage == "vision":
            status = tr("物品在前，终点在后", "Item first, then target")
        elif stage == "resolve":
            status = tr("接下来用这句读图", "Next input for vision")
        elif stage == "plan":
            status = tr("接下来生成动作", "Next input for motion")
        else:
            status = tr("仍由 v2 控制", "v2 still controls the arm")
        label(
            im,
            out,
            y + 34,
            text,
            33,
            fg,
            "bold" if stage == "resolve" else "code",
            w=355,
        )
        label(im, out, y + 79, hint, 25, NAVY, "bold", w=351)
        label(im, out, y + 120, status, 23, fg, "bold", w=353)

    def action(self, move):
        tr = self.tr
        parts = move.split()
        if len(parts) == 1:
            return (
                tr("张开夹爪", "Open gripper")
                if move == "OPEN"
                else tr("合上夹爪", "Close gripper")
            )
        _, letter, height = parts
        place = self.active_labels[letter]
        if letter == "D":
            place = tr("牛奶原位", "Milk origin")
        return place + tr("上方   ", "   ·   ") + height + " mm"

    def reference(self, im, f):
        tr = self.tr
        label(im, 869, 34, "GPU", 24, SOFT, "bold", align="c")
        label(im, 957, 34, tr("模型输入", "Model input"), 29, NAVY, "bold")
        label(
            im,
            1497,
            34,
            tr("只列本轮内容，省略固定提示", "Variable part   ·   examples omitted"),
            21,
            SOFT,
            align="r",
            w=328,
        )
        label(im, 1543, 34, tr("模型输出", "Model output"), 29, NAVY, "bold")
        label(im, 1895, 34, "Fast-RUA 9B", 23, SOFT, "bold", align="r")
        bar(im, 800, 686, 1120, 162, PAPER)
        label(im, 829, 718, tr("仿真相机", "Sim camera"), 25, NAVY, "bold", w=156)
        label(im, 829, 761, tr("首帧特写", "First crops"), 22, SOFT, w=156)
        label(im, 829, 804, tr("深度测 XY", "Depth for XY"), 22, SOFT, w=156)
        for i, (k, crop) in enumerate(self.small.items()):
            x = 1003 + i * 101
            im.paste(crop, (x, 699))
            label(im, x + 43, 810, k, 25, NAVY, "bold", align="c")
        for i, k in enumerate(("A", "D", "G")):
            label(
                im,
                1736,
                721 + i * 42,
                k + "   " + self.active_labels[k],
                25,
                NAVY,
                "bold",
                w=163,
            )

    def pipeline(self, im, f):
        tr = self.tr
        v = f["version"]
        n = f["step"]
        t = f["ns"]
        job = self.goals[v]
        phase = f["phase"]
        guided = JADE if v == 4 else BLUE if v == 2 else AMBER
        arms = BLUE if f["arm"] == 2 else JADE
        bar(im, 0, 848, 1920, 144, WHITE)
        bar(im, 0, 848, 1920, 2, HAIR)
        label(im, 27, 885, tr("决策流程", "Decision"), 26, NAVY, "bold")
        label(im, 27, 944, f"v{v}", 37, guided, "bold")
        titles = tr(
            [
                "收到改口",
                "理解对话",
                "看图选目标",
                "生成计划",
                "首行动作",
                "校验与交接",
            ],
            ["User edit", "Resolve", "Vision", "Plan", "First move", "Handover"],
        )
        vals = [
            tr("第 " + str(v) + " 句", "Message " + str(v)),
            {
                2: tr("送牛奶", "Deliver milk"),
                3: tr("放回牛奶", "Return milk"),
                4: tr("送橙汁", "Deliver juice"),
            }[v],
            job["vision"]["text"],
            job["plan"]["text"],
            job["lines"][0]["line"],
            {2: "v1 → v2", 3: "v2 → v3", 4: "v2 → v4"}[v],
        ]
        for i in range(6):
            x = 174 + i * 289
            done = i < phase
            current = phase == i
            col = guided if done else AMBER if current else FADE
            bg = (
                (MINT if v == 4 else SKY if v == 2 else WARM)
                if done
                else WARM
                if current
                else GHOST
            )
            bar(im, x, 864, 269, 110, bg, 9)
            label(im, x + 134, 893, titles[i], 23, col, "bold", align="c", w=252)
            val = (
                vals[i]
                if done
                else (tr("待校验", "Checking") if i == 5 else tr("处理中", "Working"))
                if current
                else "–"
            )
            label(
                im,
                x + 134,
                937,
                val,
                27,
                col,
                "code" if i in (2, 3, 4) and done else "bold",
                align="c",
                w=248,
            )
            if i < 5:
                bar(im, x + 269, 919, 20, 3, col if done else HAIR)
            if done:
                bar(im, x + 6, 967, 257, 5, guided, 2)
            elif current:
                milestones = [
                    self.turns[v - 1]["received_ns"],
                    *[job[k]["received_ns"] for k in ("resolve", "vision", "plan")],
                    job["lines"][0]["received_ns"],
                    self.swap,
                ]
                # Source-time position on this recorded interval, not a prediction.
                length = round(
                    257 * (t - milestones[i - 1]) / (milestones[i] - milestones[i - 1])
                )
                length = min(257, max(3, length))
                bar(im, x + 6, 966, length, 5, AMBER, 2)
                disk(im, x + 6 + length, 968, 6, AMBER)
        bar(im, 0, 992, 1920, 88, arms)
        label(im, 28, 1035, tr("机械臂", "Arm"), 28, WHITE, "bold")
        label(
            im,
            174,
            1035,
            "v" + str(f["arm"]) + "   " + f["move"],
            36,
            WHITE,
            "code",
            w=410,
        )
        label(im, 608, 1035, self.action(f["move"]), 28, WHITE, "bold", w=388)
        label(
            im,
            1020,
            1035,
            tr("第 " + str(n) + " 步", "Step " + str(n)),
            25,
            WHITE,
            "bold",
        )
        clock = (
            tr("距第 4 句   ", "Until v4   ") + f"{-f['elapsed']:.1f} ms"
            if f["elapsed"] < 0
            else tr("第 4 句后   ", "Since v4   ") + f"{f['elapsed']:.1f} ms"
        )
        label(im, 1220, 1035, clock, 24, WHITE, "bold", w=349)
        rate = (
            tr("决策慢放", "Slow replay")
            if n < 461
            else tr("搬运 4×", "Transfer 4×")
            if n < 769
            else tr("结果定格", "Final hold")
        )
        label(im, 1890, 1035, rate, 25, WHITE, "bold", align="r", w=244)

    def frame(self, f, sim):
        im = Image.new("RGB", (1920, 1080), PAPER)
        self.left(im, sim, f)
        self.reference(im, f)
        for i, lane in enumerate(f["lanes"]):
            self.lane(im, f, i, lane)
        self.pipeline(im, f)
        return im


def render(output, lang, stills=False):
    v = Decisions(lang)
    output.mkdir(exist_ok=False, parents=True)
    filename = "camera-decisions" + ("-en" if lang == "en" else "") + ".mp4"
    path = output / filename
    cues = {c["at"]: c["key"] for c in v.data["cues"]}
    todo = {}
    for f in v.data["frames"]:
        todo.setdefault(f["step"], []).append(f)
    movie = None if stills else Movie(path)
    try:
        with av.open(str(MEDIA / v.d["video"])) as src:
            for i, (orig, t) in enumerate(
                zip(src.decode(video=0), v.d["times"], strict=True)
            ):
                require(orig.pts * orig.time_base * 1000 == t, "Wrong source time")
                for f in todo.get(v.d["steps"][i]["step"], []):
                    k = cues.get(f["at"])
                    if stills and not k:
                        continue
                    image = v.frame(f, orig.to_image())
                    if k:
                        image.save(output / (k + ".png"), compress_level=1)
                    if movie:
                        movie.put(image, f["at"])
    finally:
        if movie:
            movie.close()
    require(len(list(output.glob("*.png"))) == len(CUES), "Missing decision stills")
    if movie:
        times = [f["at"] for f in v.data["frames"]]
        with av.open(str(path)) as src:
            require(not src.streams.audio, "Unexpected sound")
            require(
                [f.pts * f.time_base * 1000 for f in src.decode(video=0)] == times,
                "Wrong presentation times",
            )
        print(filename, len(times), times[-1], sha256(path.read_bytes()).hexdigest())


def preview(output, lang):
    """Downsample the rendered film for Markdown, retaining all decision times."""
    import json

    source = MEDIA / ("camera-decisions" + ("-en" if lang == "en" else "") + ".mp4")
    timing = json.loads((MEDIA.parent / "data/camera/pacing.json").read_bytes())
    times = [f["at"] for f in timing["frames"]]
    cues = {c["at"] for c in timing["cues"]}
    end = times[-1] + 50
    stamps, frames = [], []
    with av.open(str(source)) as film:
        for f, t in zip(film.decode(video=0), times, strict=True):
            require(round(f.time * 1000) == t, "Preview frame clock")
            # Thin fast transport only. Never borrow a frame from a later call.
            if (
                stamps
                and t not in cues
                and (
                    t - stamps[-1] < 125
                    or min(s for s in cues | {end} if s > t) - t < 60
                )
            ):
                continue
            stamps.append(t)
            frames.append(f.to_image().resize((1088, 612), Image.Resampling.LANCZOS))
    require(cues.issubset(stamps), "Missing decision")
    durations = [b - a for a, b in zip(stamps, stamps[1:] + [end])]
    output.mkdir(exist_ok=False, parents=True)
    path = output / source.with_suffix(".webp").name
    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:],
        quality=85,
        loop=0,
        method=3,
        duration=durations,
        allow_mixed=True,
    )
    with Image.open(path) as webp:
        elapsed = 0
        seen = set()
        for i in range(webp.n_frames):
            webp.seek(i)
            webp.load()
            seen.add(elapsed)
            elapsed += webp.info["duration"]
        require(elapsed == end and cues <= seen, "Changed decision timing")
        print(
            path.name, webp.n_frames, "frames,", elapsed, "ms,", len(cues), "decisions"
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--lang", choices=("zh", "en"), default="zh")
    choice = p.add_mutually_exclusive_group()
    choice.add_argument("--stills", action="store_true")
    choice.add_argument(
        "--preview",
        action="store_true",
        help="Make a Markdown loop from the bundled film",
    )
    a = p.parse_args()
    if a.preview:
        preview(a.output, a.lang)
    else:
        render(a.output, a.lang, a.stills)


if __name__ == "__main__":
    main()
