"""One normal-speed movie and its fully seekable evidence per named task."""

from __future__ import annotations

import argparse
import importlib
import math
from bisect import bisect_right
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw

from streamrua.bench.recorder import hashfile, save
from streamrua.v05.audit import demand, load, rows, verify_files
from streamrua.v05.catalog import DEMOS
from streamrua.v05.ledger import BASE
from streamrua.v05.timing import tracks

from .display import AMBER, FPS, LILAC, MINT, WHITE, fade, logo, stamp, text
from .encode import mux, scan
from .libero.breakfast_movie import Movie, active, clean

SCENES = {"libero": "LIBERO", "twin": "RoboTwin", "dojo": "RoboDojo"}


def caption(heard, human, language):
    """Restore punctuation only if all recognized words match, including their order."""
    if clean(heard).casefold() == clean(human).casefold():
        return human
    if language == "en":
        return heard.capitalize()
    return heard


def split(s, lang):
    limit = 24 if lang == "zh" else 54
    if len(s) <= limit:
        return [s]
    breaks = [i + 1 for i, ch in enumerate(s) if ch in " ，。！、"]
    half = len(s) // 2
    i = min(breaks, key=lambda x: abs(half - x)) if breaks else half
    return [s[:i].strip(), s[i:].strip()]


def telemetry(row, scene, env, t0):
    state = row["state"]
    joints = {"libero": "joints", "twin": "qpos", "dojo": "qpos"}[scene]
    xyz = state["eef"]
    angles = state[joints]
    if scene == "twin":
        angles = angles[:7]
    if scene == "dojo":
        angles = angles[8:14]
    return [
        row["step"],
        max(0, (row["end"] - t0) / 1e9),
        xyz,
        state["opening_mm"],
        angles,
        row["seq"],
        row["index"],
        row["hold"],
        row["owner"],
        (row["begin"] - t0) / 1e9,
        (env.solver_ns(state) - t0) / 1e9 if row["step"] else None,
        *(
            [state["right_eef"], state["right_opening_mm"], state["right_qpos"][:7]]
            if scene == "twin"
            else []
        ),
    ]


class Gallery(Movie):
    def __init__(self, root, exposures, report):
        self.path = root
        verify_files(root)
        self.report = load(report)
        self.key = self.report["key"]
        self.scene = DEMOS[self.key].scene
        self.lang = DEMOS[self.key].lang
        env = importlib.import_module(f"streamrua.v05.{self.scene}.showcase")
        events = rows(root / "events.jsonl")
        states = rows(root / "states.jsonl")
        self.trace = t = tracks(root, events, states, vector=env.motion_vector)
        index = load(exposures / "exposures.json")
        frames = index["frames"]
        self.folder = root if self.scene == "dojo" else exposures
        demand(
            self.report["source"]
            == index["source_sha256"]
            == hashfile(root / "receipts.json")
            and index["origin_ns"] == t["origin_ns"]
            and index["frame_count"] == len(frames)
            and t["metrics"] == self.report["metrics"],
            "Mismatched report or film",
        )
        self.times = [(r[1] - t["origin_ns"]) / 1e9 for r in frames]
        self.files = []
        for _, _, name, digest in frames:
            file = self.folder / name
            demand(
                file.resolve().is_relative_to(self.folder.resolve())
                and hashfile(file) == digest,
                "Changed spectator frame",
            )
            self.files.append(file)
        self.length = t["length"]
        demand(self.times[0] <= 0 < self.times[-1] <= self.length, "Film span")
        self.total = math.ceil(self.length * FPS) + 1
        self._streams(events, t, prefill=True)
        self.packets = [telemetry(r, self.scene, env, t["origin_ns"]) for r in states]
        baseline = load(BASE / f"assets/tasks/{self.key}.json")
        self.audio = t["audio"]
        for utterance, orig in zip(self.audio, baseline["voices"], strict=True):
            utterance["caption"] = caption(
                utterance["text"], orig[self.lang], self.lang
            )
            utterance.update(
                zh=orig["zh"], en=orig["en"], pcm_sha256=orig["pcm_sha256"]
            )
        t.update(
            packet_columns=[
                "step",
                "end_s",
                "tcp_m",
                "jaw_mm",
                "joint_rad",
                "seq",
                "index",
                "hold",
                "owner",
                "begin_s",
                "solver_s",
            ]
            + (
                ["right_tcp_m", "right_jaw_mm", "right_joint_rad"]
                if self.scene == "twin"
                else []
            ),
            source=self.report["source"],
            key=self.key,
            raw_events=[
                {
                    "at": (e["ns"] - t["origin_ns"]) / 1e9,
                    **{
                        k: v
                        for k, v in e.items()
                        if k
                        not in ("ns", "received", "onset_ns", "sent_ns", "start_ns")
                    },
                }
                for e in events
                if e["event"]
                in ("interrupt", "discard", "rejected", "lookahead", "blend", "stop")
            ],
            display_clock=[[i, (ns - t["origin_ns"]) / 1e9] for i, ns, *_ in frames],
        )
        self._waveform(t)

    @lru_cache(maxsize=4)  # noqa: B019 - one film per CLI process
    def frame(self, i):
        with Image.open(self.files[i]) as f:
            im = f.convert("RGB")
        fade(im, top=166, bottom=377)
        d = ImageDraw.Draw(im)
        logo(d, 75, 53, 1.1)
        a = text(d, 148, 70, "Skydive", 39, weight=720)
        text(d, 158 + a, 70, "StreamRUA", 39, weight=520)
        text(d, 1622, 70, SCENES[self.scene], 28, WHITE, weight=690, right=True)
        text(d, 1668, 70, "1×", 27, MINT)
        if not self.report["success"]:
            text(d, 590, 70, "INCOMPLETE", 25, AMBER)
        return im

    def index(self, t):
        return max(0, bisect_right(self.times, t) - 1)

    def paint(self, i):
        t = min(self.length, i / FPS)
        im = self.frame(self.index(t)).copy()
        d = ImageDraw.Draw(im)
        text(d, 1847, 70, stamp(t), 29, WHITE, right=True, family="code")
        voice = next((a for a in reversed(self.audio) if a["start"] <= t), None)
        if voice:
            color = MINT if t < voice["end"] else WHITE
            text(d, 76, 835, f"{voice['v']:02}", 31, MINT, family="code")
            d.line((141, 819, 141, 851), (148, 164, 174), 2)
            labels = split(voice["caption"], self.lang)
            for j, label in enumerate(labels):
                y = 832 if len(labels) == 1 else 807 + 42 * j
                text(
                    d,
                    169,
                    y,
                    label,
                    41 if len(labels) == 1 else 36,
                    color,
                    family="han" if self.lang == "zh" else "latin",
                    width=904,
                )
        cmd = next(
            (a for a in self.trace["actions"] if a["start"] <= t < a["end"]), None
        )
        if cmd:
            text(
                d,
                1846,
                835,
                cmd["raw"],
                28,
                (255, 213, 165),
                family="code",
                right=True,
                width=712,
            )
        elif active(self.trace["model"], t):
            text(d, 1846, 835, self.report["model"], 27, LILAC, weight=580, right=True)
        self.timeline(d, t)
        return im

    def render(self, target):
        target.mkdir(parents=True, exist_ok=False)
        movie = target / "replay.mp4"
        meta = mux(
            movie,
            (self.paint(i) for i in range(self.total)),
            self.track,
            crf=15,
            threads=7,
        )
        anchors = {0, self.total - 1}
        anchors.update(round((e["start"] + 0.48) * FPS) for e in self.audio)
        anchors.update(round(a["start"] * FPS) for a in self.trace["actions"])
        meta["validation"] = scan(
            movie, self.track, self.total, anchors, reference=self.paint
        )
        meta.update(
            source=self.report["source"],
            width=1920,
            height=1080,
            speed=1,
            attempt=1,
            exposures=len(self.times),
        )
        save(target / "film.json", meta)
        save(target / "audit.json", self.report)
        self.export_trace(target)
        # A measured carrying pose, unadorned. The film still starts at the first utterance.
        if self.scene == "libero":
            tick = self.report["score"]["physical"].get("first_bilateral_step")
            at = self.packets[tick][1] + 3.7 if tick else self.audio[-1]["start"]
        else:
            at = self.audio[1]["start"]
        with Image.open(self.files[self.index(at)]) as frame:
            frame.save(target / "poster.webp", format="WEBP", quality=93, method=5)
        print(
            self.key,
            meta["bytes"],
            "bytes. PCM correlation",
            meta["validation"]["pcm_correlation"],
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "frames", "report", "out"):
        cli.add_argument(name, type=Path)
    opts = cli.parse_args()
    Gallery(opts.run, opts.frames, opts.report).render(opts.out)
