"""A silent side-by-side monitor. Only the recorded camera is shown on the left."""

from __future__ import annotations

import argparse
import io
import json
import sys
import zipfile
from bisect import bisect_right
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import av
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.inside.render import Movie, label, bar
from tools.inside.story import require
from tools.inside.pacing import pacing

NOUN = {"milk_1": "牛奶", "orange_juice_1": "橙汁"}
SOURCES = ("scene.png", "crop-1.png", "crop-2.png")


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def miniature(z, prefix, hashes):
    strip = []
    for i, (name, digest) in enumerate(zip(SOURCES, hashes, strict=True)):
        image = Image.open(io.BytesIO(z.read(prefix + name)))
        require(
            image.mode == "RGB" and sha256(image.tobytes()).hexdigest() == digest,
            "Model input pixels",
        )
        strip.append(image.resize((132 if not i else 66, 99), Image.Resampling.LANCZOS))
    return strip


class Take:
    def __init__(self, folder):
        self.folder = folder
        self.rows = read(folder / "steps.jsonl")
        self.events = read(folder / "events.jsonl")
        self.case = json.loads((folder / "metadata.json").read_text())["case"]
        require(self.case in {"D02", "D05", "D08"}, "Four-worker take")
        self.turns = [e for e in self.events if e["event"] == "command"]
        self.start = self.turns[0]["received_ns"]
        self.end = self.rows[-1]["end_ns"]
        self.evt = {
            (e.get("seq"), e["event"]): e
            for e in self.events
            if e.get("seq") is not None
        }
        self.sides = [[] for _ in range(4)]
        self.commands = {}
        self.cues = set()
        self.rows_ms = [self.ms(r["begin_ns"]) for r in self.rows]
        self.cues.update(self.rows_ms[13:])
        with zipfile.ZipFile(folder / "inference.zip") as z:
            for name in sorted(z.namelist()):
                if not name.endswith("input.json"):
                    continue
                prefix = name.split("/")[0] + "/"
                req = json.loads(z.read(name))
                out = json.loads(z.read(prefix + "output.json"))
                k, v, w = req["seq"], req["version"], req["worker"]
                require(
                    (k, v, req["instruction"])
                    == (out["seq"], out["version"], out["instruction"]),
                    "Worker pair",
                )
                require(
                    self.evt[k, "assigned"]["worker"] == w
                    and self.evt[k, "worker_return"]["selected"] == out["selected"],
                    "Recorded assignment",
                )
                require(req["instruction"] in out["prompt"], "Prompt text")
                require((w < 2) == (req["kind"] == "observe"), "Recorded role")
                p = out.get("program")
                row = dict(
                    req=req,
                    out=out,
                    images=miniature(z, prefix, out["rgb_sha256"]),
                    start=self.ms(req["assigned_ns"]),
                    seen=self.ms(out["forward_start_ns"]),
                    answer=self.ms(out["forward_end_ns"]),
                    returned=self.ms(self.evt[k, "worker_return"]["returned_ns"]),
                    discard=None,
                    control=None,
                )
                if (k, "discard") in self.evt:
                    row["discard"] = self.ms(self.evt[k, "discard"]["at_ns"])
                if (k, "handover") in self.evt:
                    row["control"] = self.evt[k, "handover"]["step"] + 1
                if p:
                    turn = self.turns[v - 1]
                    require(
                        turn["text"] == req["instruction"] and v not in self.commands,
                        "Version",
                    )
                    row["received"] = self.ms(turn["received_ns"])
                    row["calls"] = [
                        e
                        for e in self.events
                        if e["event"] == "arm_call" and e["seq"] == k
                    ]
                    row["motion"] = self.ms(p["start_ns"])
                    row["first"] = self.ms(row["calls"][0]["decoded_ns"])
                    self.commands[v] = row
                    self.cues.update(
                        row[n]
                        for n in ("received", "seen", "answer", "motion", "first")
                    )
                self.sides[w].append(row)
        self.cues.add(0)
        closed = next(e for e in self.events if e["event"] == "closed")
        require(
            closed["status"] == "complete"
            and self.commands[len(self.turns)]["calls"][-1]["text"] == "E",
            "Program completion",
        )
        self.closed = self.ms(closed["at_ns"])
        self.cues.add(self.closed)
        self.ticks = sorted(t for t in self.cues if t >= 0)
        self.phases = {}
        phase = defaultdict(lambda: -1)
        prev = {}
        for r in self.rows[13:]:
            v = r["version"]
            if prev.get(v) != r["phase"]:
                phase[v] += 1
                prev[v] = r["phase"]
            item = self.commands[v]["calls"][phase[v]]
            require(
                item["at_ns"] <= r["begin_ns"]
                and item["text"].split()[0]
                == {"grip": "C", "release": "O"}.get(r["phase"], "G"),
                "Controller line",
            )
            self.phases[r["step"]] = item["text"]
        for v, row in self.commands.items():
            steps = [r["step"] for r in self.rows if r["version"] == v]
            require(row["control"] == (steps[0] if steps else None), "Control owner")

    def ms(self, t):
        return round((t - self.start) / 1e6)

    def sample(self, t):
        s = max(12, bisect_right(self.rows_ms, t) - 1)
        v = self.rows[s]["version"]
        latest = max(i for i, c in self.commands.items() if c["received"] <= t)
        return s, v, latest

    def shown(self, w, t):
        if w < 2:
            # Each completed review remains paired with its own images and output
            # while the following forward runs. No flicker between reviews.
            ready = [r for r in self.sides[w] if r["returned"] <= t]
            if ready:
                return ready[-1]
            started = [r for r in self.sides[w] if r["seen"] <= t]
        else:
            started = [r for r in self.sides[w] if r["start"] <= t]
        return started[-1] if started else None


def mini(im, x, y, images):
    for pic in images:
        im.paste(pic, (x, y))
        x += pic.width + 4


LEFT = 1080


def camera(pic):
    # Keep the entire vertical field. The table and both cartons lie inside the centre square.
    return pic.crop((80, 0, 560, 480)).resize((LEFT, 1080), Image.Resampling.LANCZOS)


def view(take, r, w, s, v, latest, t):
    if r is None:
        return "empty", None, None, None
    q, o = r["req"], r["out"]
    n = q["version"]
    if w < 2:
        mode = "review"
    elif n == v:
        mode = "first" if v == 1 else "active"
    elif n < latest:
        mode = "inactive"
    else:
        mode = "pending"
    names = [NOUN[p["body"]] for p in q["proposals"]]
    if w < 2:
        prompt = "实际夹着哪个饮料盒？" if q["grip_check"] else "需要执行哪个动作？"
        require(prompt in o["prompt"], "Recorded question")
    prompt = q["instruction"].rstrip("。")
    if t < (r["returned"] if w < 2 else r["answer"]):
        return mode, prompt, None, None
    result = o["selected"]
    value = (
        names[int(result) - 1]
        if result in ("1", "2")
        else "看不清"
        if q["grip_check"]
        else "询问"
    )
    score = result + "  ·  " + value
    if w < 2:
        return mode, prompt, score, None
    line = None
    if n == v:
        line = "E" if t == take.closed else take.phases[s]
    elif t >= r["first"]:
        line = r["calls"][0]["text"]
    return mode, prompt, score, line


def action_name(take, s):
    row = take.rows[s]
    name = NOUN[row["target"]]
    command = take.commands[row["version"]]
    placing_back = (
        bool(command["req"]["held"])
        and row["target"]
        == command["req"]["proposals"][command["req"]["held"] - 1]["body"]
    )
    return {
        "approach": "移到" + name + "上方",
        "descend": "下降到抓取高度",
        "grip": "闭合夹爪",
        "lift": "提起" + name,
        "carry": "移回原位上方" if placing_back else "移到篮子上方",
        "lower": "放回桌面" if placing_back else "放入篮子",
        "release": "松开夹爪",
        "retreat": "抬起夹爪",
    }[row["phase"]]


COLORS = {
    "empty": ("#f3f4f4", "#809096", "#809096"),
    "review": ("#fbfbfa", "#162329", "#4f5b62"),
    "inactive": ("#eeefef", "#637079", "#66737a"),
    "pending": ("#ffe0b7", "#733814", "#843f18"),
    "first": ("#284c73", "#ffffff", "#dcf0ff"),
    "active": ("#00695e", "#ffffff", "#cbf3eb"),
}


def board(im, take, t, s, v, latest):
    import textwrap

    x = LEFT + 36
    row = take.commands[latest]
    if t < row["motion"]:
        req = row["req"]
        hold = (
            f"手中夹着候选{req['held']}，若换物，先将它放回原处。"
            if req["held"]
            else "手中没有物品。"
        )
        fields = [
            ("上次任务", req["previous"]),
            ("仿真状态", hold),
            ("用户指令", req["instruction"]),
            ("模型问题", "仔细看两张特写，需要执行哪个动作？"),
        ]
        for i, (source, value) in enumerate(fields):
            if not value:
                continue
            require(value in row["out"]["prompt"], "Visual input excerpt")
            color = "#96431a" if source == "用户指令" else "#233740"
            label(im, x, 835 + i * 43, source, 24, "#445964")
            label(im, x + 154, 835 + i * 43, value, 27, color, w=632)
    else:
        current_prompt = latest
        accent = (
            COLORS["first" if v == 1 else "active"][0]
            if current_prompt == v
            else "#94421b"
        )
        query = (
            row["out"]["program"]["prompt"]
            .split("<|im_start|>user\n")[-1]
            .split("<|im_end|>")[0]
            .strip()
        )
        *coords, goal = query.splitlines()
        require(len(coords) == 4 and goal.startswith("Goal: "), "Motion request")
        goal_rows = textwrap.wrap(goal, width=51)
        require(len(goal_rows) <= 3, "Long goal")
        n = 21 if len(goal_rows) == 3 else 24
        gap = 27 if len(goal_rows) == 3 else 32
        y = 895 - (3 + len(goal_rows)) * gap // 2
        label(im, x, y, "仿真读数", 24, "#445964")
        label(
            im, x, y + gap + 1, "GPU " + str(row["req"]["worker"]), 22, accent, "bold"
        )
        for i, line in enumerate(coords):
            label(im, x + 154, y + gap * i, line, n, "#233740", "mono", w=630)
        label(im, x, y + gap * 4, "选 " + row["out"]["selected"] + " 后", 24, accent)
        for i, line in enumerate(goal_rows):
            label(im, x + 154, y + gap * (i + 4), line, n, accent, "mono", w=633)
    bar(im, x, 1003, 768, 1, "#c8cfce")
    current = "E" if t == take.closed else take.phases[s][0] if v else None
    for offset, op, meaning in [
        (0, "G", "移到 X Y Z"),
        (258, "C", "闭爪"),
        (447, "O", "开爪"),
        (641, "E", "结束"),
    ]:
        active = op == current
        color = COLORS["first" if v == 1 else "active"][0] if active else "#6a777d"
        label(im, x + offset, 1040, op, 31, color, "code")
        label(
            im,
            x + offset + 36,
            1040,
            meaning,
            26,
            color,
            "bold" if active else "normal",
        )
        if active:
            bar(im, x + offset, 1074, 166 if op == "G" else 102, 6, color)


def review(take, r, t):
    k = r["req"]["seq"]
    if r["discard"] is not None and r["discard"] <= t:
        return "旧指令，已丢弃"
    rec = take.evt.get((k, "review"))
    if rec is None or take.ms(rec["at_ns"]) > t:
        return "核对中"
    if rec["conflict"]:
        return "结果不一致"
    if not rec["choice"].get("target"):
        return "无法确认"
    if take.sample(t)[1] > r["req"]["version"]:
        return "上次核对一致"
    return "与接触记录一致" if rec["held"] else "与执行目标一致"


def caption(im, cue, t, step):
    accent = "#00695e" if cue["seq"] not in (7, 8) else "#963e12"
    bar(im, 0, 810, LEFT, 270, "#142736")
    label(im, 36, 847, f"实测 {t / 1000:.3f} s    /    第 {step} 步", 24, "#c2d6db")
    label(
        im,
        LEFT - 36,
        847,
        "决策慢放" if cue["slow"] else "实速",
        24,
        "#c2d6db",
        align="r",
    )
    label(im, 35, 910, cue["title"], 41, "#ffffff", "bold", w=1008)
    for i, txt in enumerate((cue["first"], cue["last"])):
        english = txt.startswith("Put carton")
        color = (
            ("#9fead7" if accent == "#00695e" else "#ffcc9b") if english else "#e3eeee"
        )
        label(
            im,
            36,
            974 + i * 49,
            txt,
            32 if english else 30,
            color,
            "code" if english else "normal",
            w=1008,
        )


def frame(take, t, cam, cue=None):
    s, v, latest = take.sample(t)
    im = Image.new("RGB", (1920, 1080), "#fbfbfa")
    im.paste(cam, (0, 0))
    if cue:
        caption(im, cue, t, s)
    x = LEFT + 36
    label(im, x, 32, "GPU", 24, "#56666f", "bold")
    label(im, x + 90, 32, "输入", 25, "#36494f")
    label(im, x + 169, 33, "仿真图像与指令", 22, "#627079")
    label(im, x + 500, 32, "输出", 25, "#36494f")
    label(im, x + 765, 33, "XYZ  /  mm", 22, "#65757b", "normal", align="r")
    for w in range(4):
        r = take.shown(w, t)
        mode, prompt, result, line = view(take, r, w, s, v, latest, t)
        bg, fg, soft = COLORS[mode]
        y = 63 + w * 182
        bar(im, LEFT, y, 1920 - LEFT, 182, bg)
        if mode in ("review", "empty"):
            bar(im, x, y, 1920 - LEFT - 72, 1, "#d3d8d6")
        if cue and w in cue["focus"] and w < 2:
            bar(im, LEFT, y, 7, 182, "#00695e")
        label(im, x + 26, y + 47, str(w), 35, fg, "bold", align="c")
        label(im, x + 26, y + 94, "复核" if w < 2 else "动作", 23, soft, align="c")
        if not r:
            continue
        label(
            im,
            x + 26,
            y + 144,
            "#" + str(r["req"]["step"]),
            21,
            soft,
            "bold",
            align="c",
        )
        if t >= r["seen"]:
            mini(im, x + 90, y + 18, r["images"])
        label(im, x + 90, y + 145, prompt, 30, fg, w=393)
        if w < 2:
            label(
                im,
                x + 424,
                y + 48,
                "夹着" if r["req"]["grip_check"] else "要拿",
                24,
                soft,
                align="c",
            )
            label(im, x + 424, y + 84, "哪盒？", 24, soft, align="c")
            label(im, x + 500, y + 66, result or "...", 33, fg, "bold")
            if result:
                label(im, x + 500, y + 142, review(take, r, t), 24, soft)
            continue
        if result:
            label(im, x + 500, y + 40, result, 33, fg, "bold")
        else:
            label(im, x + 500, y + 40, "...", 37, fg)
        if line:
            label(im, x + 500, y + 91, line, 28, fg, "mono", w=266)
            if mode in ("active", "first"):
                label(
                    im,
                    x + 500,
                    y + 144,
                    ("结束" if t == take.closed else action_name(take, s)),
                    29,
                    fg,
                )
            elif mode == "inactive" and r["discard"] is not None and t >= r["discard"]:
                label(im, x + 500, y + 144, "未执行", 27, soft)
            elif mode == "inactive":
                label(im, x + 500, y + 144, "已交接", 26, soft)
            elif mode == "pending":
                label(im, x + 500, y + 144, "等待校验", 26, soft)
    board(im, take, t, s, v, latest)
    return im


def render(folder, dst, stills, guided=False):
    take = Take(folder)
    dst.mkdir(parents=True, exist_ok=False)
    code = take.case
    require(not guided or code == "D02", "Pacing belongs to D02 only")
    run = pacing([[t, take.sample(t)[0]] for t in take.ticks]) if guided else None
    tag = "decisions" if guided else "four-" + code
    print(code, len(take.ticks), take.ticks[-1], flush=True)
    if not stills:
        out = Movie(dst / (tag + ".mp4"))
    with av.open(str(folder / "frames.mkv")) as src:
        src.streams.video[0].thread_count = 2
        frames = src.decode(video=0)
        pos = -1
        for idx, t in enumerate(take.ticks):
            s, v, n = take.sample(t)
            if stills and t not in stills:
                continue
            if s != pos:
                while pos < s:
                    f = next(frames)
                    pos += 1
                pic = f.to_image()
                require(
                    sha256(pic.tobytes()).hexdigest() == take.rows[s]["rgb_sha256"],
                    "Camera pixels",
                )
                cam = (
                    pic.resize((LEFT, 810), Image.Resampling.LANCZOS)
                    if run
                    else camera(pic)
                )
            result = frame(
                take,
                t,
                cam,
                max((q for q in run["cues"] if q["at"] <= t), key=lambda q: q["at"])
                if run
                else None,
            )
            if stills:
                result.save(dst / (str(s) + "-" + str(t) + ".png"))
            else:
                out.put(result, run["times"][idx] if run else t)
                poster = (
                    t == 1553 if run else s == {"D02": 56, "D05": 140, "D08": 42}[code]
                )
                if poster:
                    result.save(dst / (tag + ".webp"), quality=94)
    if not stills:
        out.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("dst", type=Path)
    parser.add_argument("--stills", nargs="*", type=int)
    parser.add_argument("--guided", action="store_true")
    args = parser.parse_args()
    render(args.folder, args.dst, args.stills, args.guided)
