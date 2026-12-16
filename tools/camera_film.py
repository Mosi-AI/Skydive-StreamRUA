"""Silent edit of the verified camera swap. Every arm frame appears in order.

A held frame allows the viewer to read a decision. The timing is deliberately
different from both the raw 20 Hz clip and the much slower CPU clock.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import av
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.inside.render import Movie, label, bar
from tools.inside.story import require

DATA = ROOT / "docs/data/camera/swap"
MEDIA = ROOT / "docs/media"
NAVY = "#152b38"
SOFT = "#485e6a"
PAPER = "#fcfcfa"
EDGE = "#d9e0df"
BLUE = "#244f9f"
SKY = "#e7eefc"
JADE = "#00695e"
MINT = "#d9f3e9"
# Names are human captions for this recording. Never used by the policy.
NAMES = {"G": "橙汁", "D": "牛奶", "A": "篮子"}
HOLD = {12: 1800, 146: 3500, 167: 2250, 505: 1900}


def schedule(data):
    order = [r["step"] for r in data["steps"]]
    require(order == list(range(12, 506)), "Unexpected edit")
    elapsed = 0
    for n, t in zip(order, data["times"], strict=True):
        require(t == 50 * (n - 12), "Physics time base")
        yield n, t + elapsed
        elapsed += HOLD.get(n, 0)
    # The previous frame gets the final hold as its duration. A single tail
    # sample gives MP4 an unambiguous end timestamp.
    yield 505, elapsed + data["times"][-1]


def picture(p, box, w, h):
    return p.crop(box).resize((w, h), Image.Resampling.LANCZOS)


class Edit:
    def __init__(self):
        d = json.loads((DATA / "trace.json").read_text())
        self.data = d
        self.video = MEDIA / d["video"]
        require(
            sha256(self.video.read_bytes()).hexdigest() == d["video_sha256"],
            "Changed camera clip",
        )
        self.rows = {r["step"]: r for r in d["steps"]}
        e = d["events"]
        self.book = d["regions"]["book"]
        self.turns = [q for q in e if q["event"] == "dispatch"]
        require(
            [(q["step"], q["task"]) for q in self.turns]
            == [(12, "plan"), (146, "plan"), (167, "check")],
            "Decision points",
        )
        require(
            [q["after_step"] for q in e if q["event"] == "commit"] == [12, 146],
            "Version handover",
        )
        require(
            d["summary"]["passed"] and d["config"]["clock"] == "step",
            "Unexpected episode result",
        )
        self.text = {
            (q["seq"], q["kind"]): q["text"]
            for q in e
            if q["event"] == "reply" and "text" in q
        }
        self.actor = {
            q["seq"]: q["prompt"]
            .split("<|im_end|>")[0]
            .splitlines()[-1]
            .removesuffix(":")
            for q in e
            if q.get("kind") == "motion"
        }
        require(
            all(self.actor[k].endswith("plan " + self.text[k, "plan"]) for k in (1, 2)),
            "Plan to actor",
        )
        self.answers = {i: self.text[i, "vision"].strip() for i in (1, 2, 3)}
        require(
            list(self.answers.values()) == ["G A", "D A", "D A"],
            "Labels do not describe this episode",
        )
        require(
            any(q["event"] == "check" and q["agree"] and q["seq"] == 3 for q in e),
            "Review",
        )
        self.images = {}
        for q in self.turns:
            seq = q["seq"]
            p = Image.open(DATA / f"{seq}.webp").convert("RGB")
            require(sha256(p.tobytes()).hexdigest() == q["rgb"], "Visual input")
            self.images[seq] = p
        self.tiles = {}
        for i, k in enumerate(self.book):
            x, y = 40 + 160 * (i % 4), 485 + 128 * (i // 4)
            self.tiles[k] = picture(self.images[1], (x, y, x + 118, y + 118), 73, 73)
        self.wall = (d["outcome"]["finished_ns"] - d["config"]["started_ns"]) / 1e9

    def layout(self, sim, n):
        side = 1 if n < 146 else 2
        review = n >= 167
        user = self.turns[side - 1]
        a, b = self.answers[side].split()
        row = self.rows[n]
        start = n in (12, 146)
        final = n == 505
        c = self.rows[n + 1]["control"] if start else row["control"]
        cmd = "END" if final else c["line"]
        vivid, tint = (BLUE, SKY) if side == 1 else (JADE, MINT)
        im = Image.new("RGB", (1920, 1080), PAPER)
        # Main camera at the current physical step.
        bar(im, 48, 32, 8, 44, vivid, 4)
        label(im, 75, 53, "Skydive StreamRUA", 37, NAVY, "bold")
        label(im, 459, 55, "LIBERO  /  MuJoCo", 27, SOFT)
        label(im, 1088, 55, f"第 {n} 步  /  505", 26, NAVY, "normal", align="r")
        label(im, 1144, 55, "Fast-RUA", 32, NAVY, "bold")
        label(im, 1870, 56, "9B 决策与复核   +   4B 动作", 27, SOFT, align="r")
        bar(im, 48, 96, 1822, 2, EDGE)
        im.paste(sim.resize((1040, 780), Image.Resampling.LANCZOS), (48, 119))
        if n in HOLD:
            bar(im, 70, 140, 172, 48, NAVY, 8)
            label(im, 156, 163, "定格阅读", 25, "white", "normal", align="c")
        if final:
            bar(im, 70, 806, 996, 70, JADE, 10)
            label(
                im,
                93,
                840,
                "重放评分    橙汁已放回原处，牛奶已入篮、松爪",
                31,
                "white",
                "bold",
                w=952,
            )
        # The input strip uses crops from the actual uncompressed model image.
        label(im, 48, 945, "首帧特写", 25, SOFT)
        for i, k in enumerate(self.book):
            x = 179 + i * 131
            if k in (a, b):
                bar(im, x, 910, 123, 88, tint, 9)
            label(
                im,
                x + 23,
                952,
                k,
                29,
                vivid if k in (a, b) else SOFT,
                "bold",
                align="c",
            )
            im.paste(self.tiles[k], (x + 43, 917))
        # Requested version and model's text rewrite.
        bar(im, 1144, 119, 726, 157, tint, 12)
        label(
            im,
            1169,
            150,
            ("第一条指令" if side == 1 else "用户改口") + "    v" + str(side),
            25,
            vivid,
            "bold",
        )
        label(im, 1169, 202, user["messages"][-1], 39, NAVY, "bold", w=674)
        if side == 2:
            label(
                im,
                1845,
                151,
                "上一条    " + user["messages"][-2],
                23,
                SOFT,
                align="r",
                w=450,
            )
            label(
                im, 1169, 250, "9B 补全    " + self.text[2, "resolve"], 25, vivid, w=669
            )
        else:
            label(im, 1169, 250, "夹爪为空", 25, vivid)
        label(im, 1144, 319, "9B   看图选物", 29, NAVY, "bold")
        label(
            im,
            1870,
            319,
            "全景、特写、指令  /  " + ("持有 G" if user["hand"] else "空爪"),
            24,
            SOFT,
            align="r",
            w=488,
        )
        for i, (k, t) in enumerate(((a, "物品"), (b, "目的地"))):
            x = 1144 + i * 377
            bar(im, x, 355, 349, 111, tint, 10)
            im.paste(self.tiles[k], (x + 18, 374))
            label(im, x + 115, 387, t, 23, SOFT)
            label(im, x + 115, 428, k + "    " + NAMES[k], 32, vivid, "bold")
        label(im, 1144, 505, "9B 计划", 26, NAVY, "bold")
        label(
            im, 1870, 505, self.text[side, "plan"], 27, vivid, "code", align="r", w=450
        )
        subtitle = (
            "把橙汁放进篮子" if side == 1 else "先把 G 橙汁放回去，再送 D 牛奶到 A 篮子"
        )
        label(im, 1144, 549, subtitle, 26, SOFT, w=722)
        bar(im, 1144, 584, 726, 2, EDGE)
        label(im, 1144, 627, "4B 输入节选", 26, NAVY, "bold")
        label(im, 1870, 627, self.actor[side], 25, SOFT, "mono", align="r", w=548)
        bar(im, 1144, 671, 726, 75, vivid, 10)
        label(im, 1167, 706, cmd, 34, "white", "code")
        sp = cmd.split()
        operation = sp[0]
        if operation == "MOVE":
            x, y = self.book[sp[1]]["center"][:2]
            msg = f"到 {sp[1]} {NAMES[sp[1]]} 位置，高度 {sp[2]} mm"
            note = f"深度测量    XY = ({x}, {y}) mm"
        else:
            msg = {"OPEN": "松开夹爪", "CLOSE": "闭合夹爪", "END": "执行结束"}[
                operation
            ]
            note = {
                "OPEN": "腕力已确认下方有支撑",
                "CLOSE": "手指开度用于判断是否夹到物体",
                "END": "交接后旧版提交 0 步",
            }[operation]
        label(im, 1847, 707, msg, 25, "white", "normal", align="r", w=399)
        label(im, 1144, 783, note, 24, SOFT, w=489)
        switch = "第 147 步接手" if n == 146 else "执行版本"
        label(im, 1870, 783, switch + "   v" + str(side), 23, vivid, align="r", w=220)
        bar(im, 1144, 823, 726, 174, MINT if review else "#eef2f4", 11)
        if review:
            im.paste(picture(self.images[3], (0, 0, 640, 480), 180, 135), (1162, 842))
            label(im, 1363, 860, "9B 复核    第 167 步", 26, JADE, "bold")
            label(im, 1363, 909, self.text[3, "resolve"], 25, NAVY, w=484)
            label(
                im,
                1363,
                957,
                self.answers[3] + "    目标一致，继续执行 v2",
                24,
                JADE,
                "bold",
                w=487,
            )
        elif side == 1:
            label(im, 1169, 868, "指令 v1", 26, BLUE, "bold")
            label(im, 1169, 924, "从第 13 步开始执行", 29, NAVY)
            label(
                im,
                1169,
                967,
                "字母表示模型看到的特写，物品名是回放标注。",
                23,
                SOFT,
                w=674,
            )
        else:
            label(im, 1169, 866, "v1   交接到   v2", 27, JADE, "bold")
            label(
                im, 1169, 917, "新动作通过检查，从当前位姿和速度转向", 27, NAVY, w=675
            )
            label(im, 1169, 963, "夹爪仍持有 G 橙汁", 24, SOFT)
        bar(im, 48, 1013, 1822, 2, EDGE)
        label(im, 48, 1044, "20 Hz 仿真回放，决策处定格", 23, SOFT)
        label(
            im,
            1870,
            1044,
            f"CPU 同步推理   /   模型加载后用时 {self.wall:.1f} 秒   /   省去推理等待",
            23,
            SOFT,
            align="r",
        )
        return im


def render(output):
    edit = Edit()
    output.mkdir(parents=True, exist_ok=False)
    schedule_ms = list(schedule(edit.data))
    dst = output / "camera-inside.mp4"
    film = Movie(dst)
    try:
        with av.open(str(edit.video)) as src:
            for frame, (step, t) in zip(
                src.decode(video=0), schedule_ms[:-1], strict=True
            ):
                require(
                    frame.pts * frame.time_base * 1000 == (step - 12) * 50,
                    "Unexpected camera timestamp",
                )
                image = edit.layout(frame.to_image(), step)
                if step in [12, 90, 146, 167, 211, 325, 351, 460, 505]:
                    image.save(output / f"{step}.png", compress_level=2)
                film.put(image, t)
            film.put(image, schedule_ms[-1][1])
    finally:
        film.close()
    with av.open(str(dst)) as video:
        require(not video.streams.audio, "Unexpected narration")
        expected = [t for _, t in schedule_ms]
        actual = [frame.pts * frame.time_base * 1000 for frame in video.decode(video=0)]
        require(expected == actual, "Changed film timeline")
    print(
        dst.name, sha256(dst.read_bytes()).hexdigest(), len(expected), expected[-1] + 50
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    render(p.parse_args().output)
