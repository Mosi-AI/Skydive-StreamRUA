"""One fixed native RoboDojo session. No simulator or service starts on import."""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from ...actions.dojo_isaac import _angle, _tool
from ...shared.dojo.protocol import SENSOR_SIZE
from ...shared.dojo.scene import Scene, describe
from .cues import Cues, Reading
from .motion import JointMove, joint_segment, parse
from .socket import connect
from .view import NAME, verify

SEED = 1
LAYOUT = "164125c0f871492d2d897ce21e63aac1243a3624b345033e2698d07815b69d4d"

INSTRUCTIONS = """Head RGB-D, right X5 arm only. One complete absolute command per line:
MOVE6 x y z roll pitch yaw grip ticks
MOVEJ6 x y z roll pitch yaw grip ticks
Choose the path explicitly. MOVE6 interpolates straight XYZ and shortest rotation. MOVEJ6 interpolates joints to the specified tool pose. The latter can traverse the long wrist arc and the TCP path can curve. No automatic detours or retries.
Pad midpoint XYZ in table mm: X [-200,700] right, Y [-400,60] away from the operator, Z [0,350] up. Base (300,-450,100.5). Table at Z=0. Tips extend 13 mm past the midpoint.
Angles in degrees [-180,180], Rz(yaw) Ry(pitch) Rx(roll) relative to pointing down with the closing axis along +X. Positive yaw turns +X toward +Y. The wrist joint is limited to ±3.14 rad. Approximate downward reach requires hypot(hypot(X-300,Y+450)-20,Z+141.2)<515 mm.
Grip is absolute drive 0..100 percent for 0..88 mm gap. A blocked gap can differ from the drive. Position, rotation and grip change simultaneously with smoothstep over 1..120 integer ticks at 25 Hz simulated. Each line sets every value. Joint increments over 0.5 rad/tick or unavailable IK reject the line before motion."""


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _angles(packet):
    return tuple(
        angle
        for side in ("left", "right")
        for angle in packet["joint_action"][side + "_arm_joint_state"]
    )


def _fingers(packet):
    return tuple(v for side in ("left", "right") for v in packet["fingers"][side])


def _save_depth(path, depth):
    # Build the complete small record first. A network-mounted archive then
    # receives a single write without an intervening ndarray.tofile seek.
    with io.BytesIO() as record:
        np.save(record, depth, allow_pickle=False)
        with path.open("xb") as out:
            out.write(record.getbuffer())


class Adapter(Scene):
    """The model sees head pixels, visible depth surfaces and measured encoders.

    One separate synchronous socket carries the native physics evidence. Named
    body fields are split off before any policy or speech interface can read
    the sensor packet. The recorder gets them only through state().
    """

    instructions = INSTRUCTIONS
    parse = staticmethod(parse)
    film_views = (NAME,)

    def __init__(self, connection, run_dir, receipts):
        self._receipts = receipts
        self._cues = Cues()
        self._last_drive = None
        super().__init__(connection, SEED, run_dir, capture="on_request", pose6d=True)
        worker = self.info["worker"]
        if (
            self.info["layout_sha256"] != LAYOUT
            or self.info["joint_trace_hz"] != 250
            or worker.get("film_view") not in self.film_views
            or worker.get("timed_substeps") is not True
        ):
            raise RuntimeError("Expected the fixed X5 worker with solver clocks")
        verify(self.info["film_camera"], worker["film_view"])
        (self.run_dir / "depth").mkdir()
        self.info.update(
            task="A desk in progress",
            sensor_protocol=self.instructions,
            move_syntax="MOVE6|MOVEJ6 x y z roll pitch yaw grip ticks",
            capture_policy="all drives, six settling ticks, encoder change, query or 400 ms",
        )

    def _record(self, payload):
        """Record each real exposure once. A sample never replaces physics time."""
        packet, rgb, depth, film = payload
        sampled = hasattr(self, "_feedback") and self._feedback["step"] == self.step
        if not self.step:
            self._clock = packet["sim_steps"]
        if (
            packet["step"] != self.step
            or packet["sim_steps"] != self._clock + 10 * self.step
            or len(packet["substep_joints"]) != (10 if self.step else 0)
        ):
            raise RuntimeError("Discontinuous X5 solver packets")
        if sampled:
            if self._rgb is not None or rgb is None:
                raise RuntimeError("Duplicate or missing exposure")
            packet["profile_ns"] = {
                **self._feedback["profile_ns"],
                "camera": packet["profile_ns"]["observation"],
            }
        stamp = packet["dispatcher_time"]
        if rgb is None:
            if (
                not self.step
                or stamp is not None
                or depth is not None
                or film is not None
            ):
                raise RuntimeError("Malformed physics-only frame")
        else:
            if not math.isfinite(stamp) or stamp <= self._last_exposure:
                raise RuntimeError("Stale RTX exposure")
            self._last_exposure = stamp
            self._last_host = time.monotonic_ns()
            self._last_q = _angles(packet)
            self._last_slides = _fingers(packet)
            row = {
                "step": self.step,
                "physx_step": packet["sim_steps"],
                "ns": self._last_host,
                "dispatcher_time": stamp,
                "calibration": packet["film"],
                "head_sha256": _digest(rgb),
                "depth_sha256": _digest(depth),
                "film_sha256": _digest(film),
                "camera_ns": packet["profile_ns"].get(
                    "camera", packet["profile_ns"]["observation"]
                ),
            }
            print(json.dumps(row, allow_nan=False), file=self._receipts, flush=True)
        self._evidence = packet.pop("evidence")
        self._feedback = packet
        self._rgb, self._depth, self._film = rgb, depth, film
        self._observation = None

    def _due(self):
        if self._rgb is not None:
            return True
        if self._last_drive is not None and self.step - self._last_drive <= 6:
            return True
        return (
            time.monotonic_ns() - self._last_host >= 400_000_000
            or math.dist(_angles(self._feedback), self._last_q) > 0.0002
            or math.dist(_fingers(self._feedback), self._last_slides) > 0.0001
        )

    def state(self):
        if self._due():
            self._ensure_frame()
        return super().state()

    def film_due(self):
        return self._film is not None

    def film(self):
        return self.frame()

    def observe(self):
        self._ensure_frame()
        if self._observation is not None:
            return self._observation
        # read_exact returns immutable bytes. Retain that same plane for both
        # the sensor description and the asynchronous NPY sink. Bound pending
        # writes and propagate errors here or in Scene.close().
        depth = np.frombuffer(self._depth, dtype="<f4").reshape(SENSOR_SIZE[::-1])
        while self._saves and (len(self._saves) >= 4 or self._saves[0].done()):
            self._saves.pop(0).result()
        path = self.run_dir / "depth" / f"step-{self.step:04d}.npy"
        self._saves.append(self._encoder.submit(_save_depth, path, depth))
        data = self._feedback
        encoders, _, surfaces = describe(
            self.step,
            data["arms"]["right"],
            data["joint_action"]["right_arm_joint_state"],
            1000 * sum(data["fingers"]["right"]),
            self._drive,
            data["head"],
            depth,
            pose6d=True,
        ).partition("\n")
        if encoders != self.proprioception():
            raise RuntimeError("X5 sensors out of sync")
        self._observation = surfaces
        return surfaces

    def proprioception(self):
        data = self._feedback
        tcp, pointing, closing = _tool(data["arms"]["right"])
        gap = 1000 * sum(data["fingers"]["right"])
        joints = np.degrees(data["joint_action"]["right_arm_joint_state"])
        return (
            f"Tick {self.step}. Measured TCP mm {(1000 * tcp).round(1).tolist()}, "
            f"pointing {pointing.round(3).tolist()}, closing {closing.round(3).tolist()}, "
            f"projected jaw yaw {math.degrees(_angle(closing)):.1f} deg, "
            f"arm joints deg {joints.round(1).tolist()}, gap {gap:.1f} mm, "
            f"drive {(54 * self._drive - 10) * 100 / 44:.1f}%."
        )

    def start(self, move):
        if type(move) is not JointMove:
            return super().start(move)
        if self._feedback["terminal"]:
            raise RuntimeError("Native episode ended")
        q = self._feedback["joint_action"]["right_arm_joint_state"]
        self._segment = joint_segment(move, q, self._drive, self._root_bias)
        self._age = 0

    def tick(self):
        completed = super().tick()
        self._last_drive = self.step
        return completed

    def interrupt(self):
        # Keep _action and _drive exactly. A subsequent hold repeats that
        # packet, including the explicit jaw pressure at the interrupted tick.
        self._segment = None
        self._age = 0

    def cue(self, version, quiet, active):
        tcp, _, _ = _tool(self._feedback["arms"]["right"])
        gap = sum(self._feedback["fingers"]["right"])
        sample = Reading(1000 * tcp[1], 1000 * tcp[2], 1000 * gap)
        return self._cues.ready(version, quiet, active, sample)


def create(run_dir: Path):
    return _attach(run_dir, Adapter)


def _attach(run_dir, constructor):
    """Only the explicitly selected v0.5 socket may receive a reset."""
    path = os.getenv("STREAMRUA_V05_ISAAC_SOCKET")
    if not path:
        raise RuntimeError("Set STREAMRUA_V05_ISAAC_SOCKET to your isolated worker")
    with ExitStack() as stack:
        receipts = stack.enter_context(
            (Path(run_dir) / "exposures.jsonl").open("x", encoding="utf8")
        )
        connection = connect(path)
        try:
            env = constructor(connection, run_dir, receipts)
        except BaseException:
            connection.close()
            raise
        env._cleanup = stack.pop_all()
        return env
