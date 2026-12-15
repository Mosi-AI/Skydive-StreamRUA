"""One real-time take from a verified, scripted MuJoCo episode.

Usage after simulation setup:
    ./run.sh longtake runs/<recording> output/<new-directory>

The camera and controller both use one frame per logged motion step. All time
offsets refer to the first motion step. The initial request predates that step.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import re
import sys
import wave
import zipfile
from bisect import bisect_right
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw
from scipy.signal import correlate

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from showcase import (
    AMBER,
    BG,
    JADE,
    RED,
    DIM,
    INK,
    LINE,
    MINT,
    Clip,
    action_panel,
    audio,
    camera,
    check_movie,
    font,
    logo,
    label,
    motion_strip,
    seconds,
)
from streamrua.audit import FIRST, held, physical_outcome
from streamrua.evidence import Movie, save
from streamrua.physics import CARTONS, JUICE, MILK, NAMES
from streamrua.replay import require, verify
from streamrua.scenarios import stimuli

SIZE = (1600, 900)
SPEECH = "#803e35"
FIXTURE_TEXT = "还是橙汁不对改拿牛奶放进篮子"
MODEL = "Fast-RUA-4B-SFT"
GPU = "NVIDIA GeForce RTX 4090"
TITLES = {
    "story": ("01", "早餐店的最后一单", "The last breakfast order", RED),
    "inspection": ("02", "两盒验货，原位退回", "Double inspection", MINT),
    "boomerang": ("03", "回旋订单", "Boomerang order", AMBER),
    "D05": ("D05", "抓起后换物", "A change of mind", RED),
    "D07": ("D07", "说到一半换目标", "A spoken correction", SPEECH),
}
# Each pair describes a supplied script line, never a model choice. Keep
# the actual Chinese input in the film, including the exact ASR transcript.
LINES = {
    "把橙汁放进篮子里。": ("橙汁入篮", "Put the orange juice in the basket."),
    "换成牛奶。": ("改拿牛奶", "Make that milk."),
    "先帮我确认一下，桌上有哪两种盒装饮料可选？": (
        "询问饮料",
        "Which two drinks can I choose from?",
    ),
    "我改主意了，还是要橙汁。": ("改回橙汁", "On second thought, orange juice."),
    "Pause": ("暂停", "Pause."),
    FIXTURE_TEXT: ("语音换牛奶", "Juice… no, put the milk in the basket."),
    "不要放篮子了，把手里这盒放回原位。": (
        "放回原位",
        "Put the carton back where it was.",
    ),
    "还是把手里的牛奶放进篮子。": (
        "牛奶入篮",
        "Actually, put that milk in the basket.",
    ),
    "把橙汁放回原处，改把牛奶放进篮子。": (
        "换成牛奶",
        "Return the juice. Put the milk in the basket.",
    ),
    "继续刚才的任务。": ("继续", "Resume the order."),
    "检查完了，请解除暂停，恢复之前的任务。": (
        "验完继续",
        "Inspection done. Resume the previous task.",
    ),
    "把牛奶放回原处，改把橙汁放进篮子。": (
        "换回橙汁",
        "Return the milk. Put the juice in the basket.",
    ),
}
SOURCE = {"script": "TEXT", "control": "PAUSE", "asr": "ASR FINAL"}


def offset(stamp, zero):
    return round((stamp - zero) / 1_000_000, 3)


def transcript(commands, script):
    """Do not publish arbitrary user input or captions for an edited script."""
    require(len(commands) == len(script), "Unmatched requests")
    for k, (cmd, expected) in enumerate(zip(commands, script, strict=True), 1):
        source = (
            "control"
            if "control" in expected
            else "asr"
            if "audio_fixture" in expected
            else "script"
        )
        require(
            cmd["version"] == k and cmd["source"] == source, "Unapproved input source"
        )
        require(cmd["text"] in LINES, "Review the new script or ASR transcript")
        if source == "asr":
            require(
                expected["audio_fixture"] == "zh-correction-01", "Unsupported audio"
            )
            require(cmd["text"] == FIXTURE_TEXT, "Unexpected ASR transcript")
        else:
            require(cmd["text"] == expected.get("text", "Pause"), "Edited input")


def captions(cues, language):
    def pts(ms):
        return "00:" + seconds(ms)

    lines = ["WEBVTT", ""]
    for c in cues:
        require(0 <= c["start_ms"] < c["end_ms"], "Invalid caption range")
        lines.extend((f"{pts(c['start_ms'])} --> {pts(c['end_ms'])}", c[language], ""))
    return "\n".join(lines) + "\n"


def inspect_audio(path, expected):
    """Check the actual decoded track against the original scripted waveform."""
    with wave.open(str(ROOT / "assets/zh-correction-01.wav"), "rb") as f:
        require(
            (f.getnchannels(), f.getsampwidth(), f.getframerate()) == (1, 2, 16000),
            "Audio format",
        )
        pcm = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").astype(
            np.float64
        )
    with av.open(str(path)) as src:
        require(
            len(src.streams.audio) == 1 and src.streams.audio[0].rate == 16000,
            "AAC track",
        )
        heard = np.concatenate(
            [frame.to_ndarray().ravel() for frame in src.decode(audio=0)]
        )
    matches = correlate(heard, pcm, mode="valid", method="fft")
    lag = int(matches.argmax())
    region = heard[lag : lag + len(pcm)]
    confidence = float(matches[lag] / (np.linalg.norm(region) * np.linalg.norm(pcm)))
    require(
        confidence > 0.98 and abs(lag - expected) <= 16, "Decoded speech out of sync"
    )
    return dict(
        source="zh-correction-01.wav",
        synthetic=True,
        sample_rate=16000,
        first_sample=expected,
        decoded_lag=lag,
        correlation=round(confidence, 6),
        start_ms=round(expected / 16, 3),
        duration_ms=round(len(pcm) / 16, 3),
    )


class Take(Clip):
    """Index real events, keeping displayed state and explanatory subtitles separate."""

    def __init__(self, run, case):
        super().__init__(run, case)
        self.prepare(case)
        self.crops = {}
        # Never infer the label from the body name. Use the crop order of
        # the accepted job, even after a retry on a newer image.
        with zipfile.ZipFile(run / "inference.zip") as archive:
            for version, answer in self.answers.items():
                self.crops[version] = []
                for n in (1, 2):
                    raw = archive.read(f"{answer['seq']:05}/crop-{n}.png")
                    with Image.open(io.BytesIO(raw)) as source:
                        self.crops[version].append(
                            source.convert("RGB").resize(
                                (70, 105), Image.Resampling.LANCZOS
                            )
                        )

    def prepare(self, case):
        """Everything except the RGB data is reproducible from a portable trace."""
        self.replicas = {"stream-1": 1, "stream-4": 4}[self.summary["mode"]]
        self.case = case
        self.number, self.zh, self.en, self.accent = TITLES[case]
        self.commands = [e for e in self.events if e["event"] == "command"]
        transcript(self.commands, stimuli(case)[0])
        self.final = next(
            (e["at_ns"] for e in self.text if e["event"] == "voice_final"), None
        )
        require(
            (self.voice is not None)
            == (self.final is not None)
            == any(c["source"] == "asr" for c in self.commands),
            "Incomplete speech evidence",
        )
        self.changes = self.summary["changes"]
        self.discards = {
            e["version"]: e["at_ns"]
            for e in self.events
            if e["event"] == "discard"
            and e.get("kind") == "command"
            and e.get("reason") in ("stale_version", "superseded_before_commit")
        }
        returns = {e["seq"]: e for e in self.events if e["event"] == "worker_return"}
        self.answers = {
            c["version"]: returns[c["seq"]]
            for c in self.changes
            if c.get("seq") is not None
        }
        self.index()

    def index(self):
        self.reviews = sorted(e["at_ns"] for e in self.events if e["event"] == "review")
        self.pts = [round((r["begin_ns"] - self.start) / 1e6) for r in self.rows]
        self.chapters = []
        for c, change in zip(self.commands, self.changes, strict=True):
            start = max(0, round(offset(c["received_ns"], self.start)))
            self.chapters.append(
                dict(
                    start_ms=start,
                    step=c["step"],
                    version=c["version"],
                    source=c["source"],
                    commit_step=change.get("commit_step"),
                    zh="暂停" if c["control"] == "pause" else c["text"],
                    en=LINES[c["text"]][1],
                )
            )
        self.cues = self.narration()
        self.cue_starts = [c["start_ms"] for c in self.cues]

    def narration(self):
        """Keep rapid revisions legible after the fact. Never preview a later outcome."""
        cues = []

        def add(t, zh, en):
            cues.append(dict(start_ms=max(t, 0), zh=zh, en=en))

        def step(v):
            return self.changes[v - 1]["commit_step"]

        def start(v):
            return self.pts[step(v)]

        def phase(v, kind, target):
            return next(
                r["step"]
                for r in self.rows[FIRST:]
                if r["version"] == v and r["phase"] == kind and r["target"] == target
            )

        add(
            0,
            "第一条指令，拿橙汁。",
            "The first request sends the arm towards the juice.",
        )
        if self.case == "story":
            joined = self.chapters[2]["start_ms"]
            add(
                joined,
                "v2 转向牛奶，交接才两步，v3 就来问饮料。",
                "Two steps into the v2 handover to milk, v3 asks what’s available.",
            )
            discarded = math.ceil(offset(self.discards[3], self.start))
            add(
                max(joined + 2150, discarded, start(4)),
                "v3 还在推理，v4 又改要橙汁。v3 执行了 0 步。",
                "v4 asked for juice during v3 inference. Zero steps ran under v3.",
            )
            add(
                start(5),
                "顾客叫停。夹爪仍握着橙汁。",
                "The customer pauses the arm. Both pads keep their grip.",
            )
            add(
                round(offset(self.voice, self.start)),
                "暂停中，等语音定稿再改单。",
                "The arm stays paused until the speech transcript is final.",
            )
            add(
                start(6),
                "订单改成牛奶。先把手里的橙汁送回原位。",
                "The final request is for milk. Return the juice first.",
            )
            add(
                self.pts[phase(6, "approach", MILK)],
                "橙汁放稳，转向牛奶。",
                "The juice is back on the table. Now reach for the milk.",
            )
            add(
                start(7),
                "牛奶还在手里，目的地改成原位。",
                "Still holding the milk, the arm heads back towards its starting point.",
            )
            add(
                start(8),
                "v7 要放回原位，v8 又要入篮。全程没松手。",
                "v7 asked to return the milk. v8 redirects it to the basket mid-grip.",
            )
        elif self.case in ("inspection", "boomerang", "D05"):
            add(
                start(2),
                "换成牛奶。手上的橙汁要先放回去。",
                "Switch to milk. First return the juice to the table.",
            )
            add(
                self.pts[phase(2, "approach", MILK)],
                "橙汁放稳，转向牛奶。",
                "The juice is back on the table. Now reach for the milk.",
            )
            if self.case == "inspection":
                add(
                    start(3),
                    "验货暂停，双指夹住牛奶。",
                    "Inspection pause. Both pads hold the milk.",
                )
                add(
                    start(4),
                    "保持夹持，继续原任务。",
                    "Resume with the milk still in hand.",
                )
                add(
                    start(5),
                    "继续后再改目的地，牛奶也送回原位。",
                    "After resuming, the arm redirects the milk to its original spot.",
                )
            if self.case == "boomerang":
                a, b = (self.answers[v]["selected"] for v in (1, 3))
                add(
                    start(3),
                    "又要橙汁。先把牛奶放回原位。",
                    "Juice again. The gripper returns the milk first.",
                )
                if a != b:
                    add(
                        start(3) + 1800,
                        f"同一盒橙汁，这次从候选 {a} 变成了候选 {b}。",
                        f"Same juice, new view. Its candidate number changed from {a} to {b}.",
                    )
                add(
                    self.pts[phase(3, "approach", JUICE)],
                    "牛奶放稳，第二次去取橙汁。",
                    "The milk is back. A second reach for the juice begins.",
                )
        elif self.case == "D07":
            add(
                round(offset(self.voice, self.start)),
                "听写过程中，机械臂继续靠近橙汁。",
                "The arm keeps approaching the juice during transcription.",
            )
            add(
                start(2),
                "定稿要求牛奶，动作交接。",
                "The final transcript asks for milk. The new plan takes over.",
            )

        # These visible facts derive from the contact log, independent of the requested tool.
        previous = None
        for r in self.rows[FIRST:]:
            k = r["step"]
            grip = next((o for o in CARTONS if held(r, o)), None)
            if grip and grip != previous:
                item = "milk" if grip == MILK else "orange juice"
                add(
                    self.pts[k],
                    f"双指接触，抓住{NAMES[grip]}。",
                    f"Both pads grip the {item}.",
                )
            previous = grip
        for i in self.summary["releases"]:
            r = self.rows[i]
            item = NAMES[r["target"]]
            en = "milk" if r["target"] == MILK else "juice"
            if r["destination"] == "origin":
                add(
                    self.pts[i],
                    f"{item}接触桌面后，夹爪开始松开。",
                    f"The {en} meets the table before the gripper opens.",
                )
            else:
                add(
                    self.pts[i],
                    f"篮子托住{item}，夹爪开始松开。",
                    f"The basket supports the {en} before the gripper opens.",
                )
        end = self.summary["releases"][-1]
        for r in self.rows[end + 10 :]:
            tail = self.rows[: r["step"] + 1]
            status = {o: physical_outcome(tail, o) for o in CARTONS}

            def key(o, status=status):
                if status[o]["stable_in_basket"]:
                    return "basket"
                return "origin" if status[o]["at_origin"] else None

            if key(JUICE) == "origin" and key(MILK) == "basket":
                result = (
                    ("橙汁没动，牛奶入篮。", "Juice untouched. Milk in the basket.")
                    if status[JUICE]["untouched"]
                    else (
                        "橙汁归位，牛奶入篮。",
                        "Juice back on the table. Milk in the basket.",
                    )
                )
            elif key(MILK) == "origin" and key(JUICE) == "basket":
                result = (
                    "牛奶归位，橙汁入篮。",
                    "Milk back on the table. Juice in the basket.",
                )
            elif all(key(o) == "origin" for o in CARTONS):
                result = (
                    "两盒都归位，篮子留空。",
                    "Both cartons are back. The basket stays empty.",
                )
            else:
                continue
            add(self.pts[r["step"]], *result)
            break
        else:
            raise ValueError("No supported ending")

        # Avoid one-frame subtitle flashes. Physical and request readouts still update every tick.
        readable = []
        for c in sorted(cues, key=lambda a: a["start_ms"]):
            if readable and c["start_ms"] - readable[-1]["start_ms"] < 1100:
                readable.pop()
            readable.append(c)
        return readable

    def subtitles(self):
        """The optional caption track quotes the audible line during transcription."""
        if self.voice is None:
            return self.cues
        onset = round(offset(self.voice, self.start))
        change = next(
            (
                round(offset(e["at_ns"], self.start))
                for e in self.text
                if e["event"] == "voice_partial" and "不对" in e["text"]
            ),
            None,
        )
        end = round(offset(self.final, self.start))
        before = [c for c in self.cues if c["start_ms"] < onset]
        after = [c for c in self.cues if c["start_ms"] >= end]
        if change and onset + 1000 < change < end - 1000:
            voice = [
                dict(
                    start_ms=onset,
                    zh="【合成普通话】还是橙汁……",
                    en="[Synthetic Mandarin] Orange juice…",
                ),
                dict(
                    start_ms=change,
                    zh="不对，改拿牛奶，放进篮子。",
                    en="No, put the milk in the basket.",
                ),
            ]
        else:
            voice = [
                dict(
                    start_ms=onset,
                    zh="【合成普通话】还是橙汁……不对，改拿牛奶，放进篮子。",
                    en="[Synthetic Mandarin] Juice… no, put the milk in the basket.",
                )
            ]
        return before + voice + after

    def manifest(self, duration_ms):
        # Include the first activation, which is before movie time zero.
        events = []
        for e in self.events:
            kind = e["event"]
            if kind not in (
                "command",
                "handover",
                "phase",
                "discard",
                "worker_return",
                "review",
                "voice_start",
                "voice_end",
                "voice_partial",
                "voice_final",
            ):
                continue
            if kind in ("worker_return", "discard") and e["kind"] != "command":
                continue
            point = {
                k: e[k]
                for k in (
                    "event",
                    "step",
                    "version",
                    "source",
                    "phase",
                    "seq",
                    "input_step",
                    "worker",
                    "target",
                    "reason",
                    "intent",
                    "selected",
                    "text",
                    "chunks",
                    "conflict",
                )
                if k in e
            }
            point["at_ms"] = offset(e["at_ns"], self.start)
            for field in (
                "returned_ns",
                "forward_start_ns",
                "forward_end_ns",
                "received_ns",
            ):
                if field in e:
                    point[field[:-3] + "_ms"] = offset(e[field], self.start)
            if kind == "handover":
                point.update(
                    commit_step=e["step"] + 1,
                    commit_ms=self.pts[e["step"] + 1],
                    join_ticks=e["join"]["cycles"] if e["join"] else 0,
                )
            events.append(point)

        def complete(items):
            return [
                dict(
                    c,
                    end_ms=items[i + 1]["start_ms"]
                    if i + 1 < len(items)
                    else duration_ms,
                )
                for i, c in enumerate(items)
            ]

        return dict(
            case=self.case,
            run=self.name,
            mode=self.summary["mode"],
            policy=self.policy,
            commands=self.controls.records,
            title=dict(en=self.en, zh=self.zh),
            duration_ms=duration_ms,
            model=MODEL,
            hardware=GPU,
            replicas=self.replicas,
            reviews=len(self.reviews),
            chapters=complete(self.chapters),
            cues=complete(self.cues),
            subtitles=complete(self.subtitles()),
            events=events,
            camera="agentview",
            first_step=FIRST,
            last_step=self.rows[-1]["step"],
            pts_ms=self.pts[FIRST:],
            motion_ms=self.duration,
            custom_success=self.summary["case_pass"],
            native_milk_success=self.summary["final_libero_success"],
            source_clock="Control step begin, relative to first motion step, rounded to milliseconds.",
            max_clock_rounding_ms=round(
                max(
                    abs(self.pts[i] - (r["begin_ns"] - self.start) / 1e6)
                    for i, r in enumerate(self.rows)
                    if i >= FIRST
                ),
                6,
            ),
        )

    def header(self, canvas, d, row):
        logo(canvas, 36, 26, 40)
        d.line((380, 32, 380, 60), LINE, 2)
        label(d, 406, 46, self.number, 21, self.accent, "code")
        label(d, 475, 45, self.zh, 26, INK, "zh")
        after = 475 + font(26, "zh").getlength(self.zh) + 24
        label(d, after, 46, self.en, 21, DIM, width=1000 - after)
        d.rounded_rectangle((1032, 26, 1245, 66), 7, fill=JADE)
        label(d, 1049, 45, "视觉复核", 16, MINT, "zh")
        label(d, 1123, 46, "REVIEWS", 13, MINT, "bold")
        reviewed = bisect_right(self.reviews, row["begin_ns"])
        label(d, 1230, 46, f"{reviewed:03}", 17, MINT, "code", True)
        label(d, 1472, 46, "LIBERO  /  MuJoCo", 19, DIM, "mono", True)
        d.rounded_rectangle((1492, 26, 1564, 66), 7, fill=JADE)
        label(d, 1514, 46, "1×", 20, MINT, "bold")

    def request(self, d, row):
        now = row["begin_ns"]
        v = row["requested"]
        s = self.commands[v - 1]
        partial = self.voice is not None and self.voice <= now < self.final
        if partial:
            part = next(
                (
                    e["text"]
                    for e in reversed(self.text)
                    if e["at_ns"] <= now and e["event"] == "voice_partial"
                ),
                "",
            )
            cn = (part + "…") if part else "正在聆听…"
            en = "Synthetic Mandarin speech"
            source = "ASR PARTIAL"
            color = SPEECH
        else:
            cn = self.chapters[v - 1]["zh"]
            en = self.chapters[v - 1]["en"]
            source = SOURCE[s["source"]]
            color = SPEECH if s["source"] == "asr" else self.accent
        label(d, 1036, 111, "语音转写中" if partial else "最新请求", 19, color, "zh")
        label(
            d,
            1144,
            112,
            "合成语音" if partial else "REQUEST",
            15,
            color,
            "zh" if partial else "bold",
        )
        label(
            d,
            1562,
            111,
            source if partial else f"{source}   /   v{v}",
            19,
            color,
            "mono",
            True,
        )
        label(d, 1034, 158, cn, 33, INK, "zh", width=528)
        label(d, 1036, 206, en, 23, DIM, width=526)

    def history(self, d, row):
        label(d, 1036, 489, "指令记录", 19, DIM, "zh")
        label(d, 1128, 490, "HISTORY", 15, DIM, "bold")
        label(d, 1326, 489, "收件 / s", 17, DIM, "zh", True)
        label(d, 1562, 489, "首次接管   FIRST STEP", 17, DIM, "zh", True)
        d.line((1036, 510, 1562, 510), LINE, 2)
        current = row["requested"]
        for n, v in enumerate(range(max(1, current - 3), current + 1)):
            y = 538 + n * 40
            item = self.commands[v - 1]
            change = self.changes[v - 1]
            active = v == row["version"]
            color = MINT if active else DIM
            if (
                self.discards.get(v, math.inf) <= row["begin_ns"]
                and not change["committed"]
            ):
                state = "已丢弃   DROPPED"
                color = AMBER
            elif change.get("commit_step", math.inf) <= row["step"]:
                state = f"#{change['commit_step']:03d}"
            elif v < current:
                state = "已取代   SUPERSEDED"
                color = AMBER
            else:
                state = "待接管   PENDING"
                color = AMBER
            label(d, 1036, y, f"v{v}", 20, color, "mono")
            label(
                d,
                1102,
                y - 1,
                LINES[item["text"]][0],
                21,
                INK if active else color,
                "zh",
                width=143,
            )
            clock = f"{(item['received_ns'] - self.start) / 1e9:.3f}"
            label(d, 1326, y, clock, 17, color, "mono", True)
            label(
                d,
                1562,
                y - 1,
                state,
                20,
                color,
                "zh" if state[0] != "#" else "mono",
                True,
                width=212,
            )
        d.line((1036, 690, 1562, 690), LINE, 2)

    def frame(self, image, i):
        row = self.rows[i]
        ms = self.pts[i]
        canvas = Image.new("RGB", SIZE, BG)
        d = ImageDraw.Draw(canvas)
        self.header(canvas, d, row)
        self.request(d, row)
        k = row["version"]
        action_panel(
            canvas,
            1032,
            240,
            532,
            row,
            self.controls,
            answer=self.answers.get(k),
            crops=self.crops.get(k),
        )
        self.history(d, row)
        cue = self.cues[bisect_right(self.cue_starts, ms) - 1]
        camera(
            canvas,
            image,
            36,
            94,
            960,
            720,
            self.rows,
            i,
            cue["zh"],
            cue["en"],
            self.accent,
        )

        label(d, 1036, 725, "末端速度", 19, DIM, "zh")
        label(d, 1127, 726, "TIP SPEED", 15, DIM, "bold")
        label(
            d,
            1562,
            725,
            f"{math.hypot(*row['velocity']) * 1000:.1f} mm/s",
            23,
            MINT,
            "mono",
            True,
        )
        motion_strip(d, self.rows, i, 1038, 752, 519, 55)

        end = self.pts[-1]
        d.rounded_rectangle((36, 842, 1564, 846), 2, fill=LINE)
        d.rounded_rectangle(
            (36, 842, 36 + max(1, 1528 * ms / end), 846), 2, fill=self.accent
        )
        for c in self.chapters[1:]:
            x = 36 + 1528 * c["start_ms"] / end
            d.line((x, 839, x, 849), INK if c["start_ms"] <= ms else DIM, 2)
        label(d, 36, 871, seconds(ms), 20, INK, "mono")
        label(d, 170, 870, "一镜到底", 17, self.accent, "zh")
        label(d, 254, 871, "ONE TAKE", 16, self.accent, "bold")
        label(d, 362, 871, f"{MODEL}  /  {self.replicas} × RTX 4090", 16, DIM, "mono")
        label(d, 705, 870, "真值辅助 · OSC 执行", 17, MINT, "zh")
        label(d, 873, 871, "Ground truth  /  OSC_POSE", 17, MINT, "bold")
        label(d, 1562, 871, self.name, 16, DIM, "mono", True, width=448)
        return canvas


def build(run, output):
    meta = json.loads((run / "metadata.json").read_text())
    case = meta["case"]
    require(
        case in TITLES and meta["mode"] in {"stream-1", "stream-4"},
        "Use a scripted streaming take",
    )
    count = {"stream-1": 1, "stream-4": 4}[meta["mode"]]
    require(meta["camera"] == "agentview", "Unrecognized camera")
    workers = json.loads((run / "replicas.json").read_text())["workers"]
    require(
        len(workers) == len({w["device"] for w in workers}) == count
        and all(w["model"] == MODEL and w["hardware"] == GPU for w in workers),
        "Checkpoint or hardware differs from the footer",
    )
    require(
        re.fullmatch(
            r"\d{8}-\d{6}-" + case + rf"-stream-{count}-[a-z0-9_-]+", run.name
        ),
        "Unexpected recording name",
    )
    require(verify(run)["case_pass"], "Recording did not pass verification")
    clip = Take(run, case)
    require(clip.replicas == count, "Worker count mismatch")
    output.mkdir(parents=True, exist_ok=False)
    dest = output / (case + ".mp4")
    track = dest if clip.voice is None else output / "silent.mp4"
    video = Movie(track, size=SIZE)
    source_hash = hashlib.sha256()
    try:
        for i, image in clip.source():
            source_hash.update(image.tobytes())
            video.push(clip.frame(image, i), clip.rows[i]["begin_ns"])
    finally:
        video.close()
    speech = None
    if clip.voice is not None:
        first = audio(track, dest, clip)
        speech = inspect_audio(dest, first)
        speech["final_ms"] = offset(clip.final, clip.start)
        track.unlink()
    report = check_movie(dest, clip.pts[FIRST:])
    with av.open(str(dest)) as container:
        v = container.streams.video[0]
        duration = round(v.duration * v.time_base * 1000)
    details = clip.manifest(duration)
    details.update(report, audio=speech)
    details["source_rgb_sha256"] = source_hash.hexdigest()
    details["captions_sha256"] = {}
    for language in ("en", "zh"):
        path = output / f"{case}.{language}.vtt"
        path.write_text(captions(details["subtitles"], language), encoding="utf-8")
        details["captions_sha256"][language] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
    save(output / (case + ".json"), details)
    print(
        json.dumps(
            dict(case=case, duration_ms=duration, audio=speech, **report), indent=2
        )
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    cli.add_argument("output", type=Path)
    build(**vars(cli.parse_args()))
