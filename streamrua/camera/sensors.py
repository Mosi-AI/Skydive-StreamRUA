"""One generic, class-blind visual address book per table reset.

Only an RGB-D exposure and calibration are needed. No segmentation buffer, body
lookup, task, physical contact predicate or semantic filter is available here.
Addresses refer to the first exposure, also after an item has moved.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from random import Random
from string import ascii_uppercase

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

FONT = Path(__file__).resolve().parents[2] / "docs/fonts/DM-Sans.ttf"


@dataclass(frozen=True)
class Exposure:
    color: np.ndarray
    depth: np.ndarray
    eye: np.ndarray
    rot: np.ndarray
    focal: float

    def cloud(self):
        """Inverse pinhole projection. Input is upright, axial depth in metres."""
        h, w = self.depth.shape
        if (
            (h, w) != (480, 640)
            or self.color.shape != (h, w, 3)
            or self.color.dtype != np.uint8
        ):
            raise ValueError("Expected one 640 × 480 RGB-D exposure")
        if (
            not np.all(np.isfinite(self.depth))
            or not (self.depth > 0).all()
            or not np.isfinite(self.focal)
            or self.focal <= 0
            or not np.isfinite(self.eye).all()
            or self.eye.shape != (3,)
            or self.rot.shape != (3, 3)
            or not np.allclose(self.rot.T @ self.rot, np.eye(3), atol=1e-6)
        ):
            raise ValueError("Invalid camera calibration or depth")
        v, u = np.indices((h, w))
        local = np.stack(
            [
                (u + 0.5 - w / 2) / self.focal * self.depth,
                (h / 2 - v - 0.5) / self.focal * self.depth,
                -self.depth,
            ],
            axis=-1,
        )
        return self.eye + local @ self.rot.T

    def metadata(self):
        return dict(
            eye=self.eye.tolist(),
            rot=self.rot.tolist(),
            focal=float(self.focal),
            rgb=sha256(self.color.tobytes()).hexdigest(),
            depth=sha256(self.depth.astype("<f8").tobytes()).hexdigest(),
        )

    def save(self, path):
        with path.open("xb") as f:
            np.savez_compressed(
                f,
                color=self.color,
                depth=self.depth,
                eye=self.eye,
                rot=self.rot,
                focal=self.focal,
            )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as a:
            return cls(a["color"], a["depth"], a["eye"], a["rot"], float(a["focal"]))


def regions(exposure: Exposure, shuffle: int):
    """Recover visible components from table relief. No ranking by expected role."""
    pts = exposure.cloud()
    x, y, z = pts.transpose((2, 0, 1))
    ws = (np.abs(x) < 0.42) & (np.abs(y) < 0.42)
    bins, counts = np.unique(np.round(z[ws] * 1000), return_counts=True)
    if len(counts) == 0 or counts.max() < 5000:
        raise ValueError("No dominant horizontal surface in the workspace")
    floor = bins[np.argmax(counts)] * 0.001
    if abs(floor) > 0.02:
        raise ValueError("Work surface out of calibration")
    lab, _ = ndimage.label(ws & (z - floor > 0.009) & (z - floor < 0.204))
    regions = []
    for idx, sl in enumerate(ndimage.find_objects(lab), 1):
        c = lab[sl] == idx
        if np.sum(c) < 65:
            continue
        obj = pts[sl][c] * 1000
        # Robust extrema of the exposed top surface. Tall sides would bias a
        # mean over all pixels towards the camera.
        cap = obj[obj[:, 2] > np.percentile(obj[:, 2], 98) - 2]
        top = np.percentile(cap, [1, 99], axis=0)
        regions.append(
            dict(
                center=top.mean(axis=0).round(1).tolist(),
                rect=[sl[1].start, sl[0].start, sl[1].stop, sl[0].stop],
            )
        )
    if not 1 <= len(regions) <= 16:
        raise ValueError("Visual address book is empty or too crowded")
    Random(shuffle).shuffle(regions)
    return {ascii_uppercase[i]: r for i, r in enumerate(regions)}


def catalog(first, book):
    """One square image patch for every component, no object-specific crops."""
    fo = ImageFont.truetype(str(FONT), size=38)
    canvas = Image.new("RGB", (640, 128 * ((len(book) + 3) // 4)), "white")
    draw = ImageDraw.Draw(canvas)
    for i, (letter, r) in enumerate(book.items()):
        x = i % 4 * 160
        y = i // 4 * 128
        left, t, right, b = r["rect"]
        w = max(right - left, b - t) + 10
        u, v = (left + right) // 2, (t + b) // 2
        thumb = first.crop(
            (u - w // 2, v - w // 2, u - w // 2 + w, v - w // 2 + w)
        ).resize((118, 118))
        canvas.paste(thumb, (x + 40, y + 5))
        draw.text(
            (x + 20, y + 64),
            letter,
            font=fo,
            anchor="mm",
            fill="#000000",
            stroke_width=1,
        )
    return canvas


def observation(current, details):
    if current.size != (640, 480) or details.width != 640:
        raise ValueError("Unexpected observation size")
    canvas = Image.new("RGB", (640, 480 + details.height))
    canvas.paste(current)
    canvas.paste(details, (0, 480))
    return canvas
