"""Cut list on the original camera clocks. Each unit is one 30 Hz frame."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from streamrua.bench.recorder import hashfile
from streamrua.v05.audit import demand, load

from .display import FPS, Take
from .encode import AUDIO, SPF, sound
from .lenses import INSERTS


@dataclass(frozen=True)
class Shot:
    scene: str
    start: int
    frames: int
    rate: int
    theme: str
    angle: str | None = None

    @property
    def stop(self):
        return self.start + self.frames * self.rate

    def original(self, index):
        demand(0 <= index < self.frames, "Frame outside shot")
        return self.start + index * self.rate


def second(angle, theme):
    return Shot(*INSERTS[angle], theme, angle)


# No voice from a future request is played over an earlier motion. Every gap in
# the selection remains visible on the source clock and in the shot receipt.
LIBERO = (
    Shot("libero", 0, 60, 1, "opening"),
    Shot("libero", 189, 110, 1, "edit"),
    Shot("libero", 382, 25, 2, "track"),
    Shot("libero", 540, 24, 2, "track"),
    second("pinch", "pinch"),
    second("lift", "lift"),
)
TWIN = (
    Shot("twin", 133, 66, 1, "handoff"),
    Shot("twin", 591, 14, 3, "raise"),
    Shot("twin", 720, 18, 3, "raise"),
    Shot("twin", 873, 24, 3, "raise"),
    Shot("twin", 1050, 45, 1, "reject"),
    second("transfer", "transfer"),
    Shot("twin", 1560, 102, 1, "edit"),
    Shot("twin", 1768, 22, 4, "clear"),
    Shot("twin", 1941, 55, 2, "redirect"),
    Shot("twin", 2139, 20, 3, "place"),
    Shot("twin", 2364, 28, 3, "place"),
)


def boundaries(shots):
    result = []
    seen = set()
    previous = None
    end = 0
    for shot in shots:
        demand(
            shot.start >= 0 and shot.rate >= 1 and shot.frames > 0,
            "Empty shot or invalid rate",
        )
        if shot.scene not in seen:
            seen.add(shot.scene)
            result.append((end, end))
        else:
            demand(
                previous is not None
                and shot.scene == previous.scene
                and shot.start >= previous.stop,
                "Overlap, reverse or reordered scene",
            )
        end += shot.frames
        result[-1] = (result[-1][0], end)
        previous = shot
    return result


class Chapter:
    def __init__(self, run, camera, data, lenses):
        self.take = Take(run, camera, data)
        self.inserts = Path(lenses)
        self.index = {}
        self.sha = None
        if self.take.scene in {v[0] for v in INSERTS.values()}:
            file = self.inserts / "lens.json"
            self.sha = hashfile(file)
            doc = load(file)
            demand(doc["source"] == self.take.trace["source"], "Mismatched insert")
            for f in doc["frames"]:
                k = f["frame"]
                demand(k not in self.index, "Duplicate cinema frame")
                sample, ns, *_ = self.take.frames[self.take.index(k / FPS)]
                demand(
                    f["sample"] == sample and f["stamp_ns"] == ns,
                    "Camera is ahead of recorded motion",
                )
                self.index[k] = f

    def expose(self, shot, src):
        if shot.angle is None:
            im = self.take.exposure(src / FPS)
            self.take.trace_tool(im, src / FPS)
            return im
        meta = self.index[src]
        frame = self.inserts / f"{src:05d}.png"
        demand(
            meta["insert"] == shot.angle and hashfile(frame) == meta["sha256"],
            "Cinema frame mismatch",
        )
        with Image.open(frame) as image:
            return image.convert("RGB")


class Programme:
    def __init__(self, runs, cache, data, shots, attempts):
        self.shots = shots
        self.spans = boundaries(shots)
        self.total = self.spans[-1][-1]
        self.ids = list(dict.fromkeys(s.scene for s in shots))
        self.takes = {}
        for scene in self.ids:
            number = attempts[scene]
            key = f"{scene}-{number}"
            chapter = Chapter(
                runs / scene / f"attempt-{number}",
                cache / "camera" / key,
                data,
                cache / "inserts" / key,
            )
            demand(chapter.take.scene == scene, "Scene mismatch")
            self.takes[scene] = chapter
        self.first = []
        self.annotations = []
        self.samples = np.zeros(self.total * SPF)
        self.clips = []
        self.edits = []
        self._layout()

    def _layout(self):
        voices = {k: sound(t.take) for k, t in self.takes.items()}
        f = 0
        for idx, cut in enumerate(self.shots):
            take = self.takes[cut.scene].take
            demand(cut.stop <= take.total, "Shot runs past end")
            self.first.append(f)
            bounds = (cut.start * SPF, cut.stop * SPF)
            self.edits.append({"program_frame": f, **asdict(cut)})
            for e in take.audio:
                begin, end = round(e["start"] * AUDIO), round(e["end"] * AUDIO)
                a, b = max(bounds[0], begin), min(bounds[1], end)
                if a >= b:
                    continue
                demand(cut.rate == 1, "Speech cannot be retimed")
                offset = f * SPF + a - bounds[0]
                signal = voices[cut.scene][a:b]
                self.samples[offset : offset + len(signal)] = signal
                self.clips.append(
                    {
                        "scene": cut.scene,
                        "v": e["v"],
                        "pcm_sha256": e["sha256"],
                        "excerpt": (a, b) != (begin, end),
                        "source_samples": [a, b],
                        "program_samples": [offset, offset + len(signal)],
                    }
                )
            # Retain markers for timing audits, including the rejected line.
            for e in take.trace["events"]:
                if cut.start <= e["at"] * FPS < cut.stop:
                    self.annotations.append(
                        {
                            "scene": cut.scene,
                            "type": e["type"],
                            "source_sec": e["at"],
                            "cut": idx,
                            "program_frame": f
                            + int(np.ceil((e["at"] * FPS - cut.start) / cut.rate)),
                        }
                    )
            f += cut.frames
        for scene, chapter in self.takes.items():
            shown = {r["source_sec"] for r in self.annotations if r["scene"] == scene}
            for event in chapter.take.trace["events"]:
                if event["type"] in ("interrupt", "rejected"):
                    demand(
                        event["at"] in shown,
                        "Do not remove interruptions or rejected responses",
                    )
            demand(any(c["scene"] == scene for c in self.clips), "Missing voice")
        demand(f == self.total, "Inconsistent edit length")

    def locate(self, frame):
        demand(0 <= frame < self.total, "Frame outside edit")
        key = bisect_right(self.first, frame) - 1
        cut = self.shots[key]
        n = frame - self.first[key]
        return cut, n, cut.original(n)
