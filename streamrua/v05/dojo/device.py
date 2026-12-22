"""Synchronous actuator ownership and asynchronous, sensor-only X5 vision."""

from __future__ import annotations

import gzip
import hashlib
import itertools
import json
import math
import time
from collections import deque
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import dual
from .optics import Exposure

# Allow for a full hold tick, native rendering and background RGB-D processing
# before the runtime evaluates the age of the older of two consecutive views.
IDLE_EXPOSURE_NS = 120_000_000


def _hash(data):
    return hashlib.sha256(data).hexdigest()


def _line(handle, value):
    handle.write(json.dumps(value, separators=(",", ":"), allow_nan=False) + "\n")


class Device:
    """One uninterrupted pair of drives for the lifetime of a native scene."""

    instructions = dual.INSTRUCTIONS
    parse = staticmethod(dual.parse)

    def __init__(self, session, root):
        self._session = session
        self._io = ExitStack()
        self.step = 0
        self._segment = None
        self._history = deque(maxlen=16)
        self._age = 0
        self._pulse = None
        self._last_motion = -100
        self._last_host = 0
        self._stamp = -math.inf
        self._ended = False
        self._hands = {}
        self._action = {}
        self._bias = {}
        initial = session.setup
        audit = initial["audit"]
        self._origin = audit["clock_origin"]
        self._links = audit["links"]
        self.info = {
            "hz": audit["hz"],
            "physics_hz": audit["physics_hz"],
            "robot": "Dual ARX X5",
            "arm_controller": "X5 native [-10,44] mm per slide with normalized motor commands",
            "sensor_protocol_revision": 5,
            "tactile": "Simulated anonymous contact sites on both pads, sampled at 250 Hz",
            "move_syntax": dual.SYNTAX,
            "sensor_protocol": self.instructions,
            "head_camera": initial["head"],
            "idle_exposure_threshold_ns": IDLE_EXPOSURE_NS,
            "film_camera": None,
            "layout_sha256": audit["scene"]["sha256"],
            "native_step_limit": audit["native_limit"],
            "offline_film": True,
            "integration": {
                "path": "solver.jsonl.gz",
                "metadata": "dojo.json",
                "format": "gzip JSON lines, one sample at reset then ten samples per line",
                "hz": audit["physics_hz"],
                "clock": "monotonic_ns",
            },
        }
        root = Path(root)
        try:
            (root / "depth").mkdir()
            with (root / "dojo.json").open("x", encoding="utf-8") as out:
                _line(
                    out,
                    {
                        **audit,
                        "head_camera": initial["head"],
                        "film_camera": None,
                    },
                )
            self._receipts = self._io.enter_context(
                (root / "exposures.jsonl").open("x", encoding="utf-8")
            )
            sink = self._io.enter_context((root / "solver.jsonl.gz").open("xb"))
            self._trace = self._io.enter_context(
                gzip.GzipFile(fileobj=sink, mode="wb", compresslevel=1, mtime=0)
            )
            self._record(initial, session.first, expose=True)
        except BaseException:
            self.close()
            raise

    def close(self):
        self._io.close()

    def _expose(self, header, rgb, depth):
        stamp = header["dispatcher_time"]
        if not (
            header["step"] == self.step
            and math.isfinite(stamp)
            and stamp > self._stamp
            and header["head"] == self.info["head_camera"]
        ):
            raise RuntimeError("Stale or mismatched native exposure")
        self._stamp = stamp
        self._last_host = time.monotonic_ns()
        self._head = Exposure(self.step, self._last_host, rgb, depth, header["head"])
        _line(
            self._receipts,
            {
                "step": self.step,
                "clock": self._origin + self.step * 10,
                "ns": self._last_host,
                "dispatcher_time": stamp,
                "head_sha256": _hash(rgb),
                "depth_sha256": _hash(depth),
                "film_sha256": None,
            },
        )

    def _record(self, header, buffers, *, expose):
        raw, rgb, depth, film = buffers
        if (
            (rgb is not None) != expose
            or (depth is not None) != expose
            or film is not None
            or "film" in header
            or "film_size" in header
        ):
            raise RuntimeError("Unexpected channels in native head exposure")
        samples = json.loads(raw)
        start = self._origin + (10 * (self.step - 1) + 1 if self.step else 0)
        stamps = [entry["ns"] for entry in samples]
        if (
            header["step"] != self.step
            or len(samples) != (10 if self.step else 1)
            or any(row["clock"] != start + i for i, row in enumerate(samples))
            or any(a >= b for a, b in itertools.pairwise(stamps))
            or self.step
            and self._times[-1] >= stamps[0]
        ):
            raise RuntimeError("Missing or unordered native samples")
        self._trace.write(raw)
        if self.step % 25 == 0:
            self._trace.flush()
        self._digest = _hash(raw)
        self._ended = bool(header.get("terminal", False))
        self._times = stamps
        # Full traces are for the recorder and external perturbation only.
        self._samples = samples
        self._wrist, self._q, self._pads = {}, {}, {}
        self._measured, self._applied = {}, {}
        self._tracking = {}
        self._patches = {}
        for side in dual.SIDES.values():
            arm = samples[-1]["arms"][side]
            wrist = self._wrist[side] = arm["links"][self._links[side].index("link6")]
            self._patches[side] = dual.contact_axis(
                wrist, samples[-1].get("pad_xyz", {}).get(side)
            )
            self._measured[side] = arm["q"]
            angles = self._q[side] = arm["q"][:6]
            self._applied[side] = arm["target"]
            pads = self._pads[side] = [sample["pads"][side] for sample in samples]
            if not self.step:
                self._bias[side] = dual.bias(wrist, angles)
                self._action[side + "_arm_joint_state"] = arm["target"][:6]
                raw_drive = (arm["target"][6] + 0.010) / 0.054
                self._action[side + "_ee_joint_state"] = [round(raw_drive, 7)]
            self._tracking[side] = dual.Tracking.sample(
                self.step, angles, self._applied[side][:6], self._bias[side]
            )
            self._hands[side] = dual.reading(
                wrist,
                arm["q"][6:],
                self._drive(side),
                self._hands.get(side),
                pads,
            )
        self._head = None
        if expose:
            self._expose(header, rgb, depth)

    def _drive(self, side):
        return self._action[side + "_ee_joint_state"][0]

    def read_hands(self):
        return self._hands.copy()

    @staticmethod
    def effectors(move):
        return tuple(side for side, _ in move.targets)

    def compatible(self, move):
        return all(
            abs(target.grip / 100.0 - self._drive(side)) < 1e-7
            for side, target in move.targets
        )

    def precondition(self, move, physical):
        for side in self.effectors(move):
            channel = physical.effectors[side]
            if channel.step != self.step or channel.contact == "unknown":
                return f"Missing current {side} hand feedback"
        return ""

    def remaining(self):
        return (
            (self._segment[0] - self._age) / self.info["hz"] if self._segment else 0.0
        )

    def duration(self, prev_move, move):
        return move.ticks / self.info["hz"]

    @staticmethod
    def preview(move):
        # Explicit time profiles, no speculative modification of active motion.
        return False

    def start(self, move):
        if self._ended:
            raise RuntimeError("Native episode has ended")
        plans = {
            side: dual.plan(
                side,
                target,
                self._q[side],
                self._drive(side),
                self._bias[side],
                self._hands[side].gap_mm
                if self._hands[side].contact in ("contact", "carrying")
                else 0,
            )
            for side, target in move.targets
        }
        dual.check_pair(
            self._measured,
            self._applied,
            plans,
            self._bias,
            drives={side: self._drive(side) for side in self._q},
        )
        self._segment = move.ticks, plans
        self._age = 0

    def _advance(self, action, driving):
        next_step = self.step + 1
        # Sensing cadence may follow commanded motion or elapsed time, never
        # the experiment's private knowledge that a force is about to be applied.
        if driving:
            self._last_motion = next_step
        due = (
            next_step - self._last_motion <= 8
            or time.monotonic_ns() - self._last_host >= IDLE_EXPOSURE_NS
        )
        packet = self._session.call(
            "advance",
            step=next_step,
            action=action,
            capture="head" if due else "",
            pulse=self._pulse,
        )
        self.step = next_step
        self._pulse = None
        self._action = action
        self._record(*packet, expose=due)

    def tick(self):
        if not self._segment:
            raise RuntimeError("No X5 segment")
        ticks, plans = self._segment
        action = self._action.copy()
        for side, (joints, drive) in plans.items():
            action[side + "_arm_joint_state"] = joints[self._age].tolist()
            action[side + "_ee_joint_state"] = [float(drive[self._age])]
        before = self._q
        self._advance(action, True)
        if not self._age:
            self._history.append({side: dual.Segment(self.step) for side in self._q})
        for side, segment in self._history[-1].items():
            segment.add(
                self.step,
                before[side],
                self._q[side],
                self._bias[side],
                self._pads[side],
                self._patches[side],
                tracking=self._tracking[side],
                issued_all=self._age + 1 == ticks,
            )
        self._age += 1
        if self._age < ticks:
            return False
        self._segment = None
        return True

    def interrupt(self):
        # Neither the observed load nor the issued pressure belongs to a plan.
        if self._segment and self._age:
            for segment in self._history[-1].values():
                segment.dispatch = "interrupted"
        self._segment = None
        self._age = 0

    def hold(self):
        self._advance(self._action, False)

    def exposure(self):
        return self._head

    def film_due(self):
        return False

    def film(self):
        raise RuntimeError("Spectator frames require offline replay")

    def contact_readings(self):
        values = []
        for side, pads in self._pads.items():
            patch = self._patches.get(side)
            axis = patch.describe() if patch else "unknown"
            peak = np.max(pads, axis=0).round(2).tolist()
            values.append(f"{side}: pad peaks N {peak}, local tactile axis {axis}")
        return " | ".join(values)

    def _sample_mode(self):
        if not self.step:
            return "reset"
        return "drive" if self.step == self._last_motion else "hold"

    def proprioception(self):
        rows = [
            dual.describe(
                side,
                self._wrist[side],
                self._q[side],
                hand,
                self._pads[side],
                self._applied[side],
            )
            for side, hand in self._hands.items()
        ]
        rows.append(
            "d = encoder minus active arm drive target: TCP (X,Y,Z) mm and largest "
            "absolute joint error shown signed in rad, rounded to 0.1 mm / 0.001 rad."
        )
        mode = self._sample_mode()
        if mode != "drive":
            rows.append(
                f"{mode} @{self.step} L d{self._tracking['left'].describe()} "
                f"R d{self._tracking['right'].describe()}"
            )
        if any(self._patches.values()) or any(
            s.initial_angle is not None or s.final_angle is not None
            for entry in self._history
            for s in entry.values()
        ):
            rows.append(
                "Simulated tactile axes from elongated contact patches on both pads. "
                "Angle in jaw plane from (closing cross pointing) towards -pointing, "
                "modulo 180 deg. Measured relative to the moving wrist. "
                "Not a body pose. Even constant force/gap need not imply fixed orientation. "
                "Segment suffix is first>last tick angles, missing or ? means unresolved."
            )
            for side, patch in self._patches.items():
                rows.append(
                    f"{side} tactile axis now: {patch.describe() if patch else 'unknown'}"
                )
        if self._history:
            rows.append(
                "Segment ticks. Issued means all setpoints sent. Each arm reports "
                "encoder TCP XYZ velocity at peak 40 ms speed in m/s @tick, independent "
                "4 ms pad peaks N@ms into segment (includes grip), d at last tick. "
                "No tool-tip speed or impact sensor."
            )
            for entry in self._history:
                span = entry["left"]
                rows.append(
                    f"{span.first_tick}..{span.last_tick} L {span.describe()} "
                    f"R {entry['right'].describe()} {span.dispatch}"
                )
        return f"Live tick {self.step}.\n" + "\n".join(rows)

    def status(self):
        mode = self._sample_mode()
        if mode == "drive":
            mode = f"segment dispatch {self._history[-1]['left'].dispatch}"
        return f"Control tick {self.step}, {mode}."

    def terminated(self):
        return self._ended

    def state(self):
        last = self._samples[-1]
        return {
            "step": self.step,
            "sim_time": self.step / self.info["hz"],
            "sim_steps": last["clock"],
            "profile_ns": {"encoder_samples": self._times},
            "solver_sha256": self._digest,
            "arms": self._wrist,
            "action": self._action,
            "actuator_targets": self._applied,
            "sample_mode": self._sample_mode(),
            "tracking": {side: asdict(value) for side, value in self._tracking.items()},
            "pads": self._pads,
            "segment_sensors": (
                {side: asdict(segment) for side, segment in self._history[-1].items()}
                if self._history and self._history[-1]["left"].last_tick == self.step
                else None
            ),
            "rigid": last["rigid"],
            "contacts": last["contacts"],
            "exposure_ns": self._head.ns if self._head else None,
            "terminal": self.terminated(),
        }

    def audit_samples(self):
        """Consumed exclusively by the isolated experiment driver."""
        return tuple(self._samples)

    def schedule_pulse(self, pulse):
        if self._pulse is not None:
            raise RuntimeError("A force is already queued for the next solver step")
        self._pulse = pulse
