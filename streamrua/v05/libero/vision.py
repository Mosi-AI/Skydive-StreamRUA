"""Calibrated sensor geometry. Inputs are images, pinholes and capture times."""

from __future__ import annotations

import hashlib
import json
from copy import copy
from dataclasses import asdict, dataclass
from functools import lru_cache
from time import monotonic_ns

import numpy as np
from PIL import Image

from .fixture import HZ

VIEWS = ("bench_top", "bench_front")


@lru_cache(maxsize=4)
def _rays(h, w, focal, orientation):
    rows, cols = np.mgrid[:h, :w]
    rays = np.stack(
        (
            (cols + 0.5 - w / 2) / focal,
            (rows + 0.5 - h / 2) / focal,
            np.ones_like(rows),
        ),
        axis=-1,
    )
    return np.ascontiguousarray(
        rays @ np.array(orientation).reshape(3, 3).T, dtype=np.float32
    )


@dataclass(frozen=True)
class Pinhole:
    focal: float
    camera_to_arm: np.ndarray

    def cloud(self, depth, *, workspace=False):
        """Axial depth in meters, optical frame right, down, forward. Return arm mm."""
        h, w = depth.shape
        pose = self.camera_to_arm
        rays = _rays(h, w, self.focal, tuple(pose[:3, :3].flat))
        if workspace:
            z = pose[2, 3] + depth * rays[..., 2]
            keep = (z > 0.004) & (z <= 0.235)
            # Sparse samples suffice for the surrounding horizontal plane.
            keep[::3, ::3] |= abs(z[::3, ::3]) <= 0.004
            rays, depth = rays[keep], depth[keep]
        return 1000 * (
            rays.reshape(-1, 3) * depth.reshape(-1, 1) + pose[:3, 3].astype(np.float32)
        )

    def pixel(self, xyz_mm, shape):
        h, w = shape
        pose = self.camera_to_arm
        x, y, z = (np.asarray(xyz_mm) / 1000 - pose[:3, 3]) @ pose[:3, :3]
        if z <= 0:
            return None
        u = int(np.floor(self.focal * x / z + w / 2))
        v = int(np.floor(self.focal * y / z + h / 2))
        return (u, v) if 0 <= u < w and 0 <= v < h else None


@dataclass(frozen=True)
class Patch:
    x: float
    y: float
    dx: float
    dy: float
    high: float
    support: float | None


def patches(points):
    """Anonymous connected surfaces in a horizontal cross-section.

    Do not clean up self-occlusions using segmentation or a robot mesh. A finger
    crossing the measured band can itself create or distort a patch.
    """
    import cv2

    x, y, z = points.T
    visible = points[
        (x >= 150) & (x < 900) & (np.abs(y) < 450) & (z >= -3) & (z <= 235)
    ]
    surface = visible[(visible[:, 2] > 40) & (visible[:, 2] < 100)]
    # Plan-view 2 mm bins. Close small gaps between samples of the same edge.
    raster = np.zeros((450, 450), np.uint8)
    ix = (surface[:, 0] / 2).astype(int)
    iy = ((surface[:, 1] + 450) / 2).astype(int)
    raster[iy, ix] = 1
    expanded = cv2.dilate(raster, np.ones((3, 3), np.uint8))
    count, labels = cv2.connectedComponents(expanded)
    ids = labels[iy, ix]
    output = []
    for i in range(1, count):
        shape = surface[ids == i]
        if len(shape) < 45:
            continue
        lo, hi = np.percentile(shape[:, :2], [0.5, 99.5], axis=0)
        if np.min(hi - lo) < 5:
            continue
        cx, cy = (lo + hi) * 0.5
        # Use upper surfaces inside the footprint, and probe the surrounding
        # low ring separately. Neither estimate is an invisible solid's pose.
        x, y, z = visible.T
        distance = np.maximum(
            np.maximum(lo[0] - x, x - hi[0]), np.maximum(lo[1] - y, y - hi[1])
        )
        core = z[(distance < 1) & (z > 40)]
        ring = z[(distance > 6) & (distance < 17) & (z < 40)]
        upper = np.percentile(core, 99.5)
        floor = float(np.median(ring)) if len(ring) > 10 else None
        output.append(Patch(*map(float, (cx, cy, *(hi - lo), upper)), floor))
    return sorted(output, key=lambda p: (p.y, p.x))


def _matches(before, after):
    """Report observed displacement only for reciprocal nearest surfaces."""
    if not before or not after:
        return {}

    def features(seq):
        return np.array([[r.x, r.y, r.dx, r.dy] for r in seq])

    delta = features(after)[:, None] - features(before)
    distance = np.linalg.norm(delta, axis=2)
    previous = distance.argmin(axis=1)
    current = distance.argmin(axis=0)
    return {
        i: int(j)
        for i, j in enumerate(previous)
        if current[j] == i and max(abs(delta[i, j, 2:])) < 18
    }


def visible_surfaces(pin, depth):
    """Measure connected, locally smooth surfaces without segmentation IDs.

    A depth edge may split a single body. Adjacent bodies can appear as one
    surface. Ranges describe visible pixels only and imply no hidden thickness.
    """
    import cv2

    xyz = pin.cloud(depth, workspace=False).reshape((*depth.shape, 3))
    x, y, z = xyz.transpose(2, 0, 1)
    workspace = (x >= 50) & (x <= 900) & (abs(y) <= 650) & (z >= 0) & (z <= 720)
    smooth = cv2.dilate(depth, None) - cv2.erode(depth, None) < 0.007
    _, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(workspace & smooth))
    # Cap image packet size by projected area, independent of intent or category.
    ids = sorted(range(1, len(stats)), key=lambda i: -stats[i, cv2.CC_STAT_AREA])
    for i in ids[:20]:
        u, v, width, height, pixels = stats[i]
        if pixels < 128:
            break
        box = np.s_[v : v + height, u : u + width]
        points = xyz[box][labels[box] == i]
        lo, hi = np.percentile(points, [1, 99], axis=0)
        center = (lo + hi) / 2
        pixel = pin.pixel(center, depth.shape)
        if pixel is not None:
            yield pixel, center, hi - lo


def describe(step, views, previous=None, *, profile="band"):
    """No semantic categories, task input, simulator handles or future state."""
    if profile == "surfaces":
        lines = [
            (
                f"RGB-D at t={step / HZ:.2f}s. Visible surfaces. Each row gives projected center "
                "u,v, then visible bounds center XYZ and spans XYZ in arm mm. Bounds exclude 1% tails."
            )
        ]
        for name, (pin, depth) in zip(("overhead", "side"), views, strict=True):
            lines.append(name)
            for (u, v), center, span in visible_surfaces(pin, depth):
                numbers = " ".join(f"{n:.0f}" for n in (*center, *span))
                lines.append(f"{u:.0f},{v:.0f} {numbers}")
        # These facets are not tabletop footprints. Never feed them to a
        # horizontal displacement detector or invent a velocity matching them.
        return "\n".join(lines), (step, []), []
    if profile != "band":
        raise ValueError("Unknown depth profile")
    points = np.concatenate([pin.cloud(depth, workspace=True) for pin, depth in views])
    items = patches(points)
    then, before = (step, []) if previous is None else previous
    dt = (step - then) / HZ
    matches = _matches(before, items) if dt > 0 else {}
    lines = [
        (
            f"RGB-D at t={step / HZ:.2f}s. Side-view pixel uv, XY center, XY spans, "
            "visible high Z and surrounding low Z in mm."
        )
    ]
    if matches:
        lines.append(f"Matched dXY since the prior exposure {dt:.2f}s ago, mm.")
    pin, depth = views[-1]
    records = []
    for i, item in enumerate(items):
        uv = pin.pixel((item.x, item.y, min(70, item.high)), depth.shape)
        pixel = "outside" if uv is None else f"{uv[0]},{uv[1]}"
        base = "?" if item.support is None else f"{item.support:.0f}"
        text = (
            f"uv {pixel} XY {item.x:.1f} {item.y:.1f} spans {item.dx:.0f} {item.dy:.0f}"
            f" high {item.high:.0f} low {base}"
        )
        record = dict(asdict(item), uv=uv, previous_index=matches.get(i))
        if i in matches:
            old = before[matches[i]]
            text += f" dXY {item.x - old.x:+.1f} {item.y - old.y:+.1f}"
        lines.append(text)
        records.append(record)
    if not items:
        lines.append("No resolved surfaces in band")
    return "\n".join(lines), (step, items), records


def capture(sim, name, pixels=None):
    """Read one unsegmented native camera and its physical calibration."""
    from robosuite.utils.camera_utils import get_real_depth_map

    if pixels is None:
        pixels = sim.rs.sim.render(
            width=512, height=512, camera_name=name, depth=True, segmentation=False
        )
    rgb, depth = pixels
    if not np.isfinite(depth).all() or depth.min() < 0 or depth.max() > 1:
        raise ValueError("Invalid optical depth")
    metric = get_real_depth_map(sim.rs.sim, depth[::-1]).astype(np.float32)
    extrinsic = np.eye(4)
    extrinsic[:3, :3] = sim.data.cam(name).xmat.reshape(3, 3)
    extrinsic[:3, 3] = sim.data.cam(name).xpos
    cv = sim.to_start @ extrinsic @ np.diag([1.0, -1.0, -1.0, 1.0])
    fovy = float(sim.model.cam(name).fovy[0])
    pin = Pinhole(256 / np.tan(np.radians(fovy / 2)), cv)
    return np.ascontiguousarray(rgb[::-1]), metric, pin


class Cameras:
    """One paired acquisition per requested step, archived before reuse."""

    def __init__(self, folder, sim):
        import cv2

        from ...shared.libero.sensors import ParallelCameras

        cv2.setNumThreads(1)
        self.folder = folder
        self.folder.mkdir()
        self.previous = None
        self.cached = None
        self.pair = ParallelCameras(sim)
        self.pair.camera.fixedcamid = sim.model.cam(VIEWS[0]).id

    def close(self):
        self.pair.close()

    def _acquire(self, sim):
        """Freeze the top view before yielding its detached scene to the worker."""
        self.pair._freeze()
        initial = self.previous is None
        pending = self.pair.pool.submit(
            self.pair._draw, copy(sim.model) if initial else None, sim.size
        )
        front = capture(sim, VIEWS[1])
        top = capture(sim, VIEWS[0], pending.result())
        if initial:
            reference = capture(sim, VIEWS[0])
            if any(not np.array_equal(top[i], reference[i]) for i in (0, 1)):
                raise ValueError("Detached camera differs from native RGB-D")
        return top, front

    def read(self, sim):
        step = sim.steps
        if self.previous is not None and self.previous[0] == step:
            return self.cached
        rgb, views, archive = [], [], {}
        times = [monotonic_ns()]
        pair = self._acquire(sim)
        times.append(monotonic_ns())
        for name, (photo, depth, pin) in zip(VIEWS, pair):
            rgb.append(photo)
            views.append((pin, depth))
            archive[name] = depth
            archive[name + "_camera_to_arm"] = pin.camera_to_arm
            archive[name + "_focal"] = pin.focal
        text, updated, records = describe(step, views, self.previous)
        times.append(monotonic_ns())
        photo = Image.fromarray(np.concatenate(rgb, axis=1))
        record = {
            "step": step,
            "capture_ns": times,
            "previous_step": self.previous[0] if self.previous else None,
            "patches": records,
            "measurements": text,
            "rgb": hashlib.sha256(photo.tobytes()).hexdigest(),
        }
        with (self.folder / f"{step:06d}.npz").open("xb") as out:
            np.savez(out, evidence=json.dumps(record, allow_nan=False), **archive)
        self.previous = updated
        self.cached = photo, text
        return self.cached
