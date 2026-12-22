"""Prepare immutable head RGB-D in the background while X5 physics advances."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from PIL import Image

from ...shared.dojo.protocol import SENSOR_SIZE
from ...shared.dojo.scene import describe
from ..evidence import Camera
from .adapter import _save_depth


@dataclass(frozen=True)
class Frame:
    """Only calibration, sensor planes and encoder readings can cross this boundary."""

    step: int
    ns: int
    rgb: bytes
    depth: bytes
    head: dict
    wrist: tuple
    joints: tuple
    gap: float
    drive: float

    def image(self):
        return Image.frombytes("RGB", SENSOR_SIZE, self.rgb)

    def plane(self):
        return np.frombuffer(self.depth, dtype="<f4").reshape(SENSOR_SIZE[::-1])

    def observe(self):
        raw = describe(
            self.step,
            self.wrist,
            self.joints,
            self.gap,
            self.drive,
            self.head,
            self.plane(),
            pose6d=True,
        )
        return surface_text(self.step, raw.partition("\n")[2])

    def proprioception(self):
        # Replaced at dispatch by the on-thread, current encoder reading.
        return ""


def surface_text(tick, text):
    return f"Head image and depth at tick {tick}.\n{text}"


class View:
    """One in-flight conversion and at most one queued replacement.

    Only on-demand depth arrays are persisted. The session's film sink separately
    records each native spectator exposure, including unqueried motion frames.
    """

    def __init__(self, root):
        self.directory = Path(root) / "depth"
        self.encoder = Camera(root)
        self.worker = ThreadPoolExecutor(1, "x5-surfaces")
        self.writer = ThreadPoolExecutor(1, "x5-depth")
        self.current = self.job = self.first = None
        self.busy = None
        self.saved_step = -1
        self.writes = []

    @property
    def latest_step(self):
        # Camera.last is published only after a complete depth description.
        picture = self.encoder.last
        return -1 if picture is None else picture.step

    def _read(self, env):
        frame = self.current
        if frame.step > self.saved_step:
            while self.writes and (len(self.writes) >= 4 or self.writes[0].done()):
                self.writes.pop(0).result()
            path = self.directory / f"step-{frame.step:04d}.npy"
            self.writes.append(self.writer.submit(_save_depth, path, frame.plane()))
            self.saved_step = frame.step
        return replace(self.job.result(), ns=frame.ns, encoders=env.proprioception())

    def pump(self, env):
        frame = env.exposure()
        if frame is None or (self.current and frame.step == self.current.step):
            return
        if frame.step != env.step or (self.current and self.current.step > frame.step):
            raise ValueError("Unexpected X5 exposure order")
        if self.job and not self.job.cancel():
            # The previous worker job may still be running. A single-thread
            # executor cannot start the newer one until its predecessor ends.
            if self.busy:
                self.busy.result()
            self.busy = self.job
        self.current = frame
        self.job = self.worker.submit(self.encoder.sense, frame)
        if self.first is None:
            if frame.step:
                raise ValueError("Missing first head image")
            self.first = self._read(env)

    def sense(self, env):
        self.pump(env)
        if self.current is None:
            raise RuntimeError("No RGB-D frame available")
        return self._read(env)

    def close(self):
        self.worker.shutdown(wait=True)
        self.writer.shutdown(wait=True)
        self.encoder.close()
        for pending in (self.busy, self.job, *self.writes):
            if pending:
                pending.result()


class LiveView(View):
    """Publish only finished frames. Never wait for RGB-D processing in a tick."""

    frame = None

    @property
    def latest_step(self):
        return self.frame.step if self.frame else -1

    def pump(self, env):
        if self.job is not None:
            if not self.job.done():
                return
            if self.frame is None or self.current.step != self.frame.step:
                self.frame = self._read(env)
        super().pump(env)
        if self.frame is None:
            self.frame = self.first

    def sense(self, env):
        if self.frame is None:
            raise RuntimeError("Missing initial X5 frame")
        return replace(self.frame, encoders=env.proprioception())
