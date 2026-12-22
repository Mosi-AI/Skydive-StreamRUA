"""Unlabelled, visible surfaces from a calibrated X5 head RGB-D exposure."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from PIL import Image

from ...actions.dojo_isaac import _camera, _cloud, _footprint
from ...shared.dojo.protocol import SENSOR_SIZE


def _regions(rgb, xyz):
    """Join continuous RGB-D runs and reject isolated one-pixel bridges.

    The table is z=0 in this calibration. A small numerical floor rejects
    floating-point noise without deleting thin visible layers on the table.
    No CAD models, semantic masks, prior frames or other cameras are used.
    """
    x, y, z = xyz.transpose(2, 0, 1)
    rows, cols = np.nonzero(
        (np.abs(x) < 700) & (y >= -400) & (y <= 180) & (z >= 0.005) & (z < 350)
    )
    if not len(rows):
        return
    color = np.asarray(rgb[rows, cols], dtype=np.int16)
    height = z[rows, cols]
    index = np.full(z.shape, -1, dtype=np.int32)
    index[rows, cols] = np.arange(len(rows))

    def edges(neighbor, valid, axis):
        a = np.flatnonzero(valid & (neighbor >= 0))
        b = neighbor[a]
        # About one optical pixel of height variation at the table.
        ok = (abs(height[a] - height[b]) < 1.75) & (
            np.max(abs(color[a] - color[b]), axis=1) < 128
        )
        mask = np.zeros(z.shape, dtype=bool)
        mask[rows[a[ok]], cols[a[ok]]] = True
        nearby = np.zeros_like(mask)
        if axis == 0:
            nearby[1:] = mask[:-1]
            nearby[:-1] |= mask[1:]
        else:
            nearby[:, 1:] = mask[:, :-1]
            nearby[:, :-1] |= mask[:, 1:]
        ok &= nearby[rows[a], cols[a]]
        return a[ok], b[ok]

    left, _ = edges(index[rows, cols - 1], cols != 0, 0)
    starts = np.ones(len(rows), bool)
    starts[left] = False
    ids = starts.cumsum()
    parents = list(range(ids[-1] + 1))

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    a, b = edges(index[rows - 1, cols], rows != 0, 1)
    pairs = np.stack((ids[a], ids[b]), axis=1)
    if len(pairs):
        changed = np.r_[True, (pairs[1:] != pairs[:-1]).any(axis=1)]
        for u, v in pairs[changed].tolist():
            parents[root(u)] = root(v)
    labels = np.array([root(i) for i in range(len(parents))])[ids]
    area = np.bincount(labels)
    order = labels.argsort(kind="stable")
    begin = area.cumsum() - area
    for label in np.argsort(-area)[:40]:
        if area[label] < 64:
            break
        group = order[begin[label] : begin[label] + area[label]]
        yield rows[group], cols[group]


def _plateaus(row, col, z):
    """Full 4-connected components at the displayed maximum with 3x3 support."""
    height = np.rint(10 * z)
    top = height == height.max()
    if top.all() or top.sum() < 9:
        return
    y, x = row[top], col[top]
    # A false border keeps flood fills inside the patch, even at image edges.
    y0, x0 = y.min() - 1, x.min() - 1
    mask = np.zeros((np.ptp(y) + 3, np.ptp(x) + 3), dtype=bool)
    mask[y - y0, x - x0] = True
    core = np.lib.stride_tricks.sliding_window_view(mask, (3, 3)).all(axis=(-2, -1))
    width = mask.shape[1]
    unseen = mask.ravel()
    for seed in np.flatnonzero(np.pad(core, 1)).tolist():
        if not unseen[seed]:
            continue
        group = [seed]
        unseen[seed] = False
        for i in group:
            for j in (i - 1, i + 1, i - width, i + width):
                if unseen[j]:
                    unseen[j] = False
                    group.append(j)
        r, c = np.divmod(group, width)
        yield r + y0, c + x0


def _mean_rgb(pixels):
    r, g, b = np.rint(pixels.mean(axis=0)).astype(int)
    return f"#{r:02x}{g:02x}{b:02x}"


def surfaces(rgb, xyz):
    lines = []
    for row, col in _regions(rgb, xyz):
        u, v = round(float(col.mean())), round(float(row.mean()))
        points = xyz[row, col]
        z, xy = points[:, 2], points[:, :2]
        length, width, axis = _footprint(xy)
        if length < 1:
            continue
        angle = math.degrees(math.atan2(axis[1], axis[0]))
        if angle >= 90:
            angle -= 180
            axis = -axis
        basis = np.array([axis, (-axis[1], axis[0])]) / length
        pos = xy @ basis.T
        lo, hi = pos.min(axis=0), pos.max(axis=0)
        x, y = (lo + hi) * 0.5 @ basis
        minus = pos[:, 0] < lo[0] + 0.2 * length
        plus = pos[:, 0] > hi[0] - 0.2 * length
        start = np.ptp(pos[minus, 1])
        end = np.ptp(pos[plus, 1])
        line = (
            f"{u},{v} {_mean_rgb(rgb[row, col])} "
            f"{x:.1f},{y:.1f} {z.min():.1f}..{z.max():.1f} "
            f"{length:.0f}x{width:.0f} {angle:.0f} {start:.0f}/{end:.0f}"
            f" {np.median(z[minus]):.1f}/{np.median(z[plus]):.1f}"
        )
        for r, c in sorted(_plateaus(row, col, z), key=lambda rc: rc[1].mean()):
            sample = xyz[r, c, :2]
            cx, cy = sample.mean(axis=0)
            dx, dy = np.ptp(sample, axis=0)
            line += f" | {cx:.1f},{cy:.1f} {dx:.0f}x{dy:.0f} {_mean_rgb(rgb[r, c])}"
        lines.append((u, line))
    return "\n".join(line for _, line in sorted(lines))


@dataclass(frozen=True)
class Exposure:
    step: int
    ns: int
    rgb: bytes
    depth: bytes
    head: dict

    def image(self):
        return Image.frombytes("RGB", SENSOR_SIZE, self.rgb)

    def plane(self):
        return np.frombuffer(self.depth, dtype="<f4").reshape(SENSOR_SIZE[::-1])

    def observe(self):
        rgb = np.frombuffer(self.rgb, np.uint8).reshape((*SENSOR_SIZE[::-1], 3))
        xyz = _cloud(self.plane(), *_camera(self.head))
        return (
            f"Head RGB-D tick {self.step}. Visible patches incl. robot, can merge or split. "
            "Table mm. Occlusion biases boxes. Columns: pixel u,v RGB boxCenterX,Y "
            "surfaceZ length×width longAxisDeg_from_+X widthAtMinusEnd/PlusEnd "
            "medianSurfaceZAtMinusEnd/PlusEnd. On uneven patches each | suffix gives "
            "visible mean X,Y and X×Y spans in mm, mean RGB for a 4-connected region "
            "at max Z rounded to 0.1 mm with a 3×3 pixel core.\n" + surfaces(rgb, xyz)
        )

    def proprioception(self):
        # LiveView attaches the encoder sample current at dispatch.
        return ""
