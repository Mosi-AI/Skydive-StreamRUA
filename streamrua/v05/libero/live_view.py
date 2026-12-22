"""A bounded asynchronous RGB-D pair for the moving-tray simulator.

The physics owner freezes both complete visual scenes before dispatch. Each
OSMesa worker owns a single scene and context. Only immutable arrays are
passed to a bounded evidence writer so disk compression never delays a view.
"""

from __future__ import annotations

import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from copy import copy
from dataclasses import dataclass
from pathlib import Path
from threading import get_ident
from time import monotonic_ns as now

import numpy as np
from PIL import Image

from .vision import VIEWS, Pinhole, capture, describe

SIZE = 512
PERIOD = 5


@dataclass(frozen=True)
class Snapshot:
    """Read-only pair with the common owner-side exposure timestamp."""

    step: int
    ns: int
    image: Image.Image
    sensors: str
    patches: list[dict]


def _calibration(sim, name):
    cam = sim.data.cam(name)
    transform = np.eye(4)
    transform[:3, :3] = cam.xmat.reshape(3, 3)
    transform[:3, 3] = cam.xpos
    pose = sim.to_start @ transform @ np.diag([1.0, -1.0, -1.0, 1.0])
    focal = 256 / np.tan(np.radians(float(sim.model.cam(name).fovy[0]) / 2))
    return Pinhole(focal, pose)


def _metric(raw, near, far):
    # Same expression and precision as robosuite.get_real_depth_map.
    if not (
        0 < near < far and np.isfinite(raw).all() and raw.min() >= 0 and raw.max() <= 1
    ):
        raise ValueError("Invalid optical depth or clipping planes")
    depth = (near / (1.0 - raw[::-1] * (1.0 - near / far))).astype(np.float32)
    if not np.all(np.isfinite(depth) & (depth > 0)):
        raise ValueError("Invalid metric depth")
    return depth


@dataclass(frozen=True)
class _Features:
    pin: Pinhole
    depth: np.ndarray
    points: np.ndarray

    def matches(self, pin, depth):
        return (
            self.pin.focal == pin.focal
            and np.array_equal(self.pin.camera_to_arm, pin.camera_to_arm)
            and np.array_equal(self.depth, depth)
        )

    def cloud(self, depth, *, workspace):
        if depth is not self.depth:
            raise ValueError("Misaligned depth cache")
        return self.points if workspace else self.pin.cloud(depth)

    def pixel(self, xyz, shape):
        return self.pin.pixel(xyz, shape)


@dataclass(frozen=True)
class _Frame:
    rgb: np.ndarray
    features: _Features
    draw_ns: tuple[int, int]
    ready_ns: int
    reused: bool


class _Lens:
    """No live simulation references leave the owner thread."""

    def __init__(self, model, name, maxgeom):
        import mujoco as mj

        self.name = name
        self.camera = mj.MjvCamera()
        self.camera.type = mj.mjtCamera.mjCAMERA_FIXED
        self.camera.fixedcamid = model.cam(name).id
        self.scene = mj.MjvScene(model, maxgeom=maxgeom)
        self.gl = self.context = self.features = None
        self.executor = ThreadPoolExecutor(1, thread_name_prefix=name)

    def freeze(self, sim, native):
        import mujoco as mj

        mj.mjv_updateScene(
            sim.model,
            sim.data,
            native.vopt,
            native.pert,
            self.camera,
            mj.mjtCatBit.mjCAT_ALL,
            self.scene,
        )
        return _calibration(sim, self.name)

    def draw(self, model, pin, near, far):
        import mujoco as mj

        start = now()
        if model is not None:
            self.gl = mj.GLContext(max_width=SIZE, max_height=SIZE)
            self.gl.make_current()
            options = model.vis.global_
            options.offwidth = max(options.offwidth, SIZE)
            options.offheight = max(options.offheight, SIZE)
            self.context = mj.MjrContext(model, mj.mjtFontScale.mjFONTSCALE_150)
            mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_OFFSCREEN, self.context)
        rect = mj.MjrRect(0, 0, SIZE, SIZE)
        rgb = np.empty((SIZE, SIZE, 3), np.uint8)
        raw = np.empty((SIZE, SIZE), np.float32)
        mj.mjr_render(rect, self.scene, self.context)
        mj.mjr_readPixels(rgb, raw, rect, self.context)
        end = now()
        depth = _metric(raw, near, far)
        hit = self.features is not None and self.features.matches(pin, depth)
        if not hit:
            self.features = _Features(pin, depth, pin.cloud(depth, workspace=True))
        return _Frame(
            np.ascontiguousarray(rgb[::-1]), self.features, (start, end), now(), hit
        )

    def _release(self):
        try:
            if self.context is not None:
                self.context.free()
                self.context = None
        finally:
            if self.gl is not None:
                self.gl.free()
                self.gl = None

    def close(self):
        try:
            self.executor.submit(self._release).result()
        finally:
            self.executor.shutdown(wait=True)


def _verify(frames, references):
    for name, frame, (rgb, depth, pin) in zip(VIEWS, frames, references, strict=True):
        if not (
            rgb.dtype == frame.rgb.dtype
            and depth.dtype == frame.features.depth.dtype
            and np.array_equal(rgb, frame.rgb)
            and frame.features.matches(pin, depth)
        ):
            raise ValueError(f"Detached {name} differs from native RGB-D or optics")


class _Archive:
    """Only the analysis thread advances the chronological feature history."""

    def __init__(self, folder, profile="band"):
        self.folder = Path(folder)
        self.profile = profile
        self.folder.mkdir()
        self.previous = self.current = None
        self._writer = ThreadPoolExecutor(1, thread_name_prefix="depth-archive")
        self._pending = None

    def _save(self, step, evidence, archive):
        with (self.folder / f"{step:06d}.npz").open("xb") as out:
            np.savez_compressed(
                out, evidence=json.dumps(evidence, allow_nan=False), **archive
            )

    def close(self):
        self._writer.shutdown(wait=True)
        if self._pending is not None:
            self._pending.result()

    def finish(self, step, freeze, tasks, references):
        frames = tuple(task.result() for task in tasks)
        if references is not None:
            _verify(frames, references)
        start = now()
        views = [(f.features, f.features.depth) for f in frames]
        text, updated, records = describe(step, views, self.previous, profile=self.profile)
        photo = Image.fromarray(np.concatenate([f.rgb for f in frames], axis=1))
        result = Snapshot(step, freeze[0], photo, text, records)
        evidence = {
            "step": step,
            "previous_step": self.previous[0] if self.previous else None,
            "rgb": hashlib.sha256(photo.tobytes()).hexdigest(),
            "measurements": text,
            "profile": self.profile,
            "patches": records,
            "freeze_ns": freeze,
            "render_ns": {
                name: f.draw_ns for name, f in zip(VIEWS, frames, strict=True)
            },
            "features_ready_ns": [f.ready_ns for f in frames],
            "cloud_reused": [f.reused for f in frames],
            "native_pair_verified": references is not None,
            "analysis_ns": [start, now()],
        }
        evidence["capture_ns"] = [
            freeze[0],
            max(f.draw_ns[1] for f in frames),
            evidence["analysis_ns"][1],
        ]
        archive = {}
        for name, (features, depth) in zip(VIEWS, views, strict=True):
            archive[name] = depth
            archive[name + "_camera_to_arm"] = features.pin.camera_to_arm
            archive[name + "_focal"] = features.pin.focal
        if self._pending is not None:
            self._pending.result()
        self._pending = self._writer.submit(self._save, step, evidence, archive)
        self.previous = updated
        self.current = result
        return result


class LiveView:
    """Sample at most once every five controls. Busy exposures skip new work."""

    def __init__(self, folder, sim, *, profile="band"):
        import cv2

        if (
            os.getenv("MUJOCO_GL") != "osmesa"
            or sim.size != SIZE
            or sim.calibrated_cameras is not None
        ):
            raise ValueError("Expected native 512 px OSMesa cameras")
        cv2.setNumThreads(1)
        self._owner = get_ident()
        self._model_id = id(sim.model)
        self._archive = _Archive(folder, profile)
        self._last = self._job = None
        with ExitStack() as stack:
            stack.callback(self._archive.close)
            limit = sim.rs.sim._render_context_offscreen.scn.maxgeom
            self._lenses = []
            for name in VIEWS:
                lens = _Lens(sim.model, name, limit)
                self._lenses.append(lens)
                stack.callback(lens.close)
            self._analysis = stack.enter_context(
                ThreadPoolExecutor(1, thread_name_prefix="rgbd")
            )
            self._stack = stack.pop_all()

    def _check(self, sim):
        if (
            self._stack is None
            or get_ident() != self._owner
            or id(sim.model) != self._model_id
        ):
            raise RuntimeError("Closed view or wrong simulation owner")

    def _submit(self, sim, *, first):
        native = sim.rs.sim._render_context_offscreen
        models = [copy(sim.model) if first else None for _ in self._lenses]
        step, start = sim.steps, now()
        pins = [lens.freeze(sim, native) for lens in self._lenses]
        extent = sim.model.stat.extent
        near = sim.model.vis.map.znear * extent
        far = sim.model.vis.map.zfar * extent
        freeze = (start, now())
        tasks = [
            lens.executor.submit(lens.draw, model, pin, near, far)
            for lens, model, pin in zip(self._lenses, models, pins, strict=True)
        ]
        references = [capture(sim, name) for name in VIEWS] if first else None
        self._last = step
        self._job = self._analysis.submit(
            self._archive.finish, step, freeze, tasks, references
        )

    def initial(self, sim) -> Snapshot:
        self._check(sim)
        if self._job is not None:
            raise RuntimeError("Initial view already acquired")
        self._submit(sim, first=True)
        return self._job.result()

    def pump(self, sim) -> bool:
        self._check(sim)
        if self._job is None:
            raise RuntimeError("Verify the initial pair first")
        if not self._job.done():
            return False
        self._job.result()  # Already complete. Propagate any capture error.
        if sim.steps < self._last:
            raise ValueError("Nonmonotonic camera clock")
        if sim.steps - self._last < PERIOD:
            return False
        self._submit(sim, first=False)
        return True

    def latest(self) -> Snapshot | None:
        job = self._job
        if job is not None and job.done():
            job.result()
        return self._archive.current

    def close(self):
        if self._stack is not None:
            stack, self._stack = self._stack, None
            with stack:
                if self._job is not None:
                    self._job.result()
