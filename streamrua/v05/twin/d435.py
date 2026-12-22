"""Unlabelled, read-only D435 exposures for the 10 Hz transfer sessions."""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from time import monotonic_ns as now

import numpy as np

from ..evidence import Picture, _png
from .vision import describe

PERIOD = 3


def message(step, rgb, depth, intrinsic, extrinsic, height):
    if rgb.shape != (480, 640, 3) or depth.shape != (480, 640):
        raise ValueError("Wrong D435 resolution")
    if not np.isfinite(depth).all() or not np.any(depth > 0):
        raise ValueError("Invalid optical depth")
    regions = describe(rgb, depth, intrinsic, extrinsic, height)
    return "\n".join(
        [
            (
                f"Head RGB-D at tick {step}, 640x480. Visible high-chroma surfaces only, "
                "possibly occluded. UV from top left. Table XYZ mm. Top XY is visible "
                "upper-face rectangle center, width x height and angle of width from +X."
            ),
            *(regions or ["No visible regions."]),
        ]
    )


def readback(camera):
    # RoboTwin quantizes alpha before masking optical depth in mm.
    rgba = (camera.get_picture("Color") * 255).clip(0, 255).astype(np.uint8)
    depth = (-camera.get_picture("Position")[..., 2] * 1000.0).astype(np.float64)
    depth *= rgba[..., 3] / 255
    return rgba[..., :3].copy(), depth


class LiveCamera:
    """Owner submits one exposure. Readback cannot race another update_render.

    The main loop advances PhysX with native rendering disabled. Only the
    completed RGB-D planes, calibration and clock enter feature extraction.
    The pending slot includes archival, so memory and disk pressure are bounded.
    """

    def __init__(self, root, *, describe=message, refresh_at_reset=False):
        self.describe = describe
        self.refresh_at_reset = refresh_at_reset
        self.folder = root / "depth"
        self.worker = ThreadPoolExecutor(1, "d435")
        self.encode = ThreadPoolExecutor(1, "rgb")
        self.first = self.last = self.pending = self.cached = None
        self.submitted = -PERIOD

    def _analyze(
        self,
        step,
        start,
        submitted,
        intrinsic,
        extrinsic,
        height,
        *,
        camera=None,
        planes=None,
    ):
        rgb, depth = readback(camera) if planes is None else planes
        read = now()
        pixels = rgb.tobytes()
        digest = hashlib.sha256(pixels).hexdigest()
        if self.cached and self.cached[0] == digest:
            ready = self.cached[1]
        else:
            ready = self.encode.submit(_png, (640, 480), pixels)
            self.cached = (digest, ready)
        text = self.describe(step, rgb, depth, intrinsic, extrinsic, height)
        packet = Picture(step, start, text, "", digest, ready)
        ready.result()
        metadata = {
            "step": step,
            "capture_ns": [start, submitted, read, now()],
            "rgb": digest,
            "sensors": text,
        }
        self.last = packet
        with (self.folder / f"{step:06d}.npz").open("xb") as stream:
            np.savez_compressed(
                stream, rgb=rgb, depth=depth, evidence=json.dumps(metadata)
            )
        return packet

    def pump(self, env):
        if self.pending is not None:
            if not self.pending.done():
                return False
            self.pending.result()
        if env.step - self.submitted < PERIOD:
            return False
        if self.first is None and not self.refresh_at_reset:
            if env.step != 0 or env.task.render_freq:
                raise ValueError(
                    "Need the settled initial frame and exclusive camera access"
                )
            self.first = self._analyze(
                0,
                *env.first_exposure,
                env._intrinsic,
                env._extrinsic,
                env._table_z,
                planes=(env._rgb, env._depth),
            )
        else:
            bank = env.task.cameras
            sensor = bank.static_camera_list[
                bank.static_camera_name.index("head_camera")
            ]
            if not (
                np.array_equal(sensor.get_intrinsic_matrix(), env._intrinsic)
                and np.array_equal(sensor.get_extrinsic_matrix(), env._extrinsic)
            ):
                raise ValueError("D435 calibration changed")
            start = now()
            env.task.scene.update_render()
            sensor.take_picture()
            args = (
                env.step,
                start,
                now(),
                env._intrinsic,
                env._extrinsic,
                env._table_z,
            )
            if self.first is None:
                if env.step != 0 or env.task.render_freq:
                    raise ValueError("Expected the settled reset and exclusive camera access")
                # Shader warm-up may predate readiness by seconds. Capture again
                # at the true session boundary instead of relabelling a stale frame.
                self.first = self._analyze(*args, camera=sensor)
            else:
                self.pending = self.worker.submit(self._analyze, *args, camera=sensor)
        self.submitted = env.step
        return True

    @property
    def frame(self):
        """Latest complete Picture, stamped at capture, never at consumption."""
        if self.pending and self.pending.done():
            self.pending.result()
        return self.last

    @property
    def latest_step(self):
        frame = self.frame
        return -1 if frame is None else frame.step

    def sense(self, env):
        if self.pending and self.pending.done():
            self.pending.result()
        picture = replace(
            self.last, encoders=f"Live tick {env.step}. " + env.proprioception()
        )
        if self.first.step == picture.step:
            self.first = picture
        return picture

    def close(self):
        self.worker.shutdown(wait=True)
        self.encode.shutdown(wait=True)
        if self.pending:
            self.pending.result()


def verify(root, info, controls):
    """Recompute each optical description, then bind it to all model queries."""
    k = np.array(info["intrinsic_cv"])
    e = np.array(info["extrinsic_cv"])
    frames = {}
    previous = -PERIOD
    for path in sorted((root / "depth").glob("*.npz")):
        step = int(path.stem)
        with np.load(path, allow_pickle=False) as source:
            rgb, depth = source["rgb"], source["depth"]
            record = json.loads(str(source["evidence"]))
        stamps = record["capture_ns"]
        if not (
            step == record["step"]
            and step - previous >= PERIOD
            and step < len(controls)
            and len(stamps) == 4
            and stamps == sorted(stamps)
            and (not step or stamps[0] >= controls[step]["end"])
            and record["rgb"] == hashlib.sha256(rgb.tobytes()).hexdigest()
            and record["sensors"] == message(step, rgb, depth, k, e, info["table_z_m"])
        ):
            raise ValueError(f"D435 evidence mismatch at {step}")
        frames[step] = record
        previous = step
    if 0 not in frames:
        raise ValueError("No initial exposure")
    ages = []
    for path in sorted((root / "queries").glob("*/input.json")):
        query = json.loads(path.read_text())
        frame = frames[query["image_step"]]
        if not (
            query["step"] >= frame["step"]
            and frame["rgb"] == query["rgb"]
            and frame["capture_ns"][0] == query["captured_ns"]
            and frame["capture_ns"][-1] <= query["created_ns"]
            and frame["sensors"] == query["sensors"]
        ):
            raise ValueError("Model received an inconsistent exposure")
        ages.append((query["created_ns"] - query["captured_ns"]) / 1e6)
    if not ages:
        raise ValueError("No camera queries")
    return {"exposures": len(frames), "queries": len(ages), "query_age_ms": ages}
