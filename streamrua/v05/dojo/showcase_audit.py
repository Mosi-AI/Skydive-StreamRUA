"""Post-run verification for the original two spoken X5 directions.

No worker connection or simulation. Command text authority is checked by the
shared stream audit. This pass compares each actuator target, every native
finger sample and the physical result against that command stream.
"""

from __future__ import annotations

import bisect
import hashlib
import math
from pathlib import Path

import numpy as np

from ...actions.isaac_audit import (
    _ARM,
    _JAW,
    _forward,
    _integer,
    _joints,
    _number,
    _require,
)
from ...shared.dojo.audit import (
    _actuators,
    _arc,
    _check_pose,
    _frame,
    _PoseReference,
    _rotation_error,
)
from ...shared.dojo.protocol import SENSOR_SIZE
from ...shared.dojo.scene import describe
from ...shared.dojo.score import LIMITS, physical
from .adapter import LAYOUT, SEED
from .audit import JointReference, _calibration, physical_timing, timeline
from .physical import _centre
from .score import _exposures, _json, _rows
from .showcase import Showcase, _check_key
from .showcase_view import surface_text

# Additional gallery checks. The thresholds in shared.dojo.score stay unchanged.
ELEVATED_MM = 40
MIN_TRAVEL_MM = 0.1


class Reference:
    """Independently integrate one tick of the recorded cubic speed envelope."""

    def __init__(self, line, joints, drive, bias, entry, prior_speed):
        raw = line.removeprefix("GUARD ")
        self.joint = raw.split()[:1] == ["MOVEJ6"]
        self.linear = None
        if self.joint:
            self.path = JointReference(raw, joints, drive, bias)
            ref = self.path.ref
        else:
            self.linear = ref = _PoseReference(raw, joints, drive, bias)
        self.length = math.dist(ref.initial, ref.goal)
        self.ticks = ref.ticks
        self.entry = self.rate = _number(entry)
        self.position = self.exit = 0.0
        self.age = 0
        self.done = False
        if self.entry:
            _require(
                self.length >= 0.012 - 1e-9
                and prior_speed > 0
                and abs(self.entry - min(prior_speed / self.length, 1 / self.ticks))
                < 1e-7,
                "unmatched X5 entry velocity",
            )

    def _clock(self, clock):
        _require(
            not self.done
            and _integer(clock["age"]) == self.age + 1
            and _number(clock["entry"]) == self.entry,
            "incorrect X5 segment age",
        )
        self.exit = _number(clock["exit"])
        _require(
            0 <= self.entry <= 1 / self.ticks
            and 0 <= self.exit <= 1 / self.ticks + 1e-12,
            "invalid boundary speed",
        )
        if self.entry or self.exit:
            r = self.linear
            _require(
                r is not None
                and r.length <= 0.04
                and self.ticks >= 4
                and self.length >= 0.012 - 1e-9
                and abs(r.drive - r.opening) <= 1e-10,
                "retimed turn or jaw change",
            )
        # Coefficients of the cubic through the current and final sample with
        # the two endpoint speeds. Updating these every tick also handles a
        # preview arriving or being cancelled in the middle of a command.
        count = self.ticks - self.age
        slope = (1 - self.position) / count
        c = (3 * slope - 2 * self.rate - self.exit) / count
        d = (self.rate + self.exit - 2 * slope) / (count * count)
        position = self.position + self.rate + c + d
        rate = self.rate + 2 * c + 3 * d
        _require(
            self.position < position <= 1 + 1e-10
            and rate >= -1e-10
            and abs(_number(clock["progress"]) - position) < 1e-9
            and abs(_number(clock["rate"]) - rate) < 1e-9,
            "incorrect X5 time profile",
        )
        self.position, self.rate = position, rate
        self.age += 1
        self.done = self.age == self.ticks

    def check(self, q, drive, clock):
        self._clock(clock)
        if self.joint:
            _require(self.path.check(q, drive) == self.done, "incomplete joint blend")
            return
        r = self.linear
        u = self.position
        point, x, y = _forward(q, r.bias)
        frame = _frame(x, y)
        target = tuple(a + u * (b - a) for a, b in zip(r.initial, r.goal, strict=True))
        _require(
            all(abs(a - b) <= 0.5 for a, b in zip(q, r.q, strict=True))
            and math.dist(point, target) <= 1e-9
            and _rotation_error(r.first, r.last, frame, u) < 1e-7
            and abs(_arc(r.previous, frame) - r.length * (u - r.progress)) < 2e-7
            and abs(drive - (r.drive + (r.opening - r.drive) * u)) < 1e-10,
            "X5 packet differs from absolute model pose, aperture or path",
        )
        r.q, r.progress, r.previous = q, u, frame


def verify_drives(rows):
    prior = rows[0]["state"]
    bias = _calibration(prior)
    _check_pose(prior, bias)
    reset = target = prior["joints"]
    _joints(reset, command=False)
    _require(
        prior["action"] is None and not prior["substep_joints"], "pre-actuated reset"
    )
    current = ref = None
    holds = joined = joint_blends = 0
    seen = set()
    for row in rows[1:]:
        state = row["state"]
        action, clock = state["action"], state["path_clock"]
        _joints(action, command=True)
        if row["hold"]:
            _require(
                clock is None and action == target and row["done"],
                "changed drive during hold",
            )
            current = None
            holds += 1
        else:
            key = row["seq"], row["index"], row["line"]
            if key != current:
                _require(key not in seen, "restarted X5 command")
                seen.add(key)
                speed = ref.exit * ref.length if current and ref.done else 0
                ref = Reference(
                    row["line"],
                    prior["joints"][_ARM],
                    target[_JAW][0],
                    bias,
                    clock["entry"],
                    speed,
                )
                joined += int(ref.entry > 0)
                joint_blends += int(ref.joint)
                current = key
            _require(
                all(action[k] == reset[k] for k in reset if k.startswith("left_")),
                "unexpected left-arm actuation",
            )
            ref.check(action[_ARM], action[_JAW][0], clock)
            _require(row["done"] == ref.done, "incorrect control duration")
            target = action
        _check_pose(state, bias)
        _actuators(prior, state)
        prior = state
    _require(ref and ref.done, "unfinished final move")
    return {
        "moves": len(seen),
        "joint_moves": joint_blends,
        "joined_translations": joined,
        "holds": holds,
        "solver_samples": 10 * (len(rows) - 1),
    }


def _sensors(root, info, rows, shots, seq, doc):
    image, live = _integer(doc["image_step"]), _integer(doc["step"])
    exposure = shots[image]
    # A final film-only exposure may arrive at the same control tick after
    # dispatch. Compare host receipt times, not merely image step numbers.
    latest = max(
        (tick for tick, shot in shots.items() if shot["ns"] <= doc["created_ns"]),
        default=-1,
    )
    _require(
        doc["seq"] == seq
        and image == latest <= live
        and doc["captured_ns"] == exposure["ns"] <= doc["created_ns"]
        and doc["rgb"] == exposure["head_sha256"],
        "unexpected camera step or exposure",
    )
    depth = np.load(root / "depth" / f"step-{image:04d}.npy", allow_pickle=False)
    _require(
        depth.shape == SENSOR_SIZE[::-1]
        and depth.dtype == "<f4"
        and hashlib.sha256(depth.tobytes()).hexdigest() == exposure["depth_sha256"],
        "unexpected X5 depth",
    )
    # The image can be older than the current encoders while holding still.
    # The two independent terms of describe use only their own measured data.
    state = rows[live]["state"]
    encoders, _, surfaces = describe(
        live,
        state["arms"]["right"],
        state["joints"][_ARM],
        state["opening_mm"],
        (state["action"] or state["joints"])[_JAW][0],
        info["head_camera"],
        depth,
        pose6d=True,
    ).partition("\n")
    _require(
        doc["encoders"] == encoders and doc["sensors"] == surface_text(image, surfaces),
        "altered X5 measurement text",
    )


def verify_views(root, info, rows, first, drives):
    shots = _exposures(root, rows, info, film_views=Showcase.film_views)
    for tick, shot in shots.items():
        row = rows[tick]
        state = row["state"]
        # The optional final still can be requested after a physics-only
        # hold. Every drive is captured synchronously at its own solver state.
        if not row["hold"] or state["head_sha256"] is not None:
            _require(
                state["head_sha256"] == shot["head_sha256"]
                and state["depth_sha256"] == shot["depth_sha256"]
                and state["dispatcher_time"] == shot["dispatcher_time"],
                "image differs from X5 solver receipt",
            )
    inputs = {}
    for path in sorted((root / "queries").glob("*/input.json")):
        seq = int(path.parent.name)
        doc = _json(path)
        _sensors(root, info, rows, shots, seq, doc)
        inputs[seq] = doc
    for row in rows:
        if not row["hold"]:
            q = inputs[row["seq"]]
            _require(
                q["version"] == row["owner"] and q["step"] < row["step"],
                "wrong sensor owner or order",
            )
    query = inputs[rows[drives[2]]["seq"]]
    tick = query["image_step"]
    state = rows[tick]["state"]
    body = state["objects"][first]
    _require(
        drives[1] <= tick < drives[2]
        and body["supported"]
        and not body["bilateral"]
        and state["opening_mm"] > LIMITS["open_mm"],
        "no observation after letting go",
    )
    return {
        "after_release_image_step": tick,
        "spectator": info["worker"]["film_view"],
        "verified_policy_inputs": len(inputs),
        "verified_film_frames": len(shots),
        "max_image_age_ticks": max(
            q["step"] - q["image_step"] for q in inputs.values()
        ),
    }


def _elevated(states, key):
    items = [s["objects"][key] for s in states]
    initial = items[0]["pose"][2]
    above = [
        i for i, o in enumerate(items) if o["pose"][2] - initial > ELEVATED_MM / 1000
    ]
    span = items[above[0] : above[-1] + 1] if above else []
    missing = sum(10 - item["bilateral"].bit_count() for item in span)
    insufficient = sum(
        item["bilateral"].bit_count() < LIMITS["bilateral_substeps"] for item in span
    )
    supported = sum(bool(item["supported"]) for item in span)
    return {
        "ticks": len(span),
        "missing_bilateral_substeps": missing,
        "insufficient_ticks": insufficient,
        "supported_ticks": supported,
        "continuous": bool(span) and not insufficient and not supported,
    }


def _at_speech(rows, first, stamp):
    """Last measured substep at a host timestamp, without look-ahead.

    Finger and support bits are per solver sample. Body poses are available
    only at each complete control tick and are never interpolated here.
    """
    boundaries = [r["state"]["profile_ns"]["encoder_samples"][0] for r in rows[1:]]
    index = bisect.bisect_right(boundaries, stamp)
    _require(index >= 2, "not enough X5 samples before the spoken edit")
    row = rows[index]
    state = row["state"]
    clock = state["profile_ns"]["encoder_samples"]
    sub = bisect.bisect_right(clock, stamp) - 1
    bias = _calibration(rows[0]["state"])

    def point(r):
        qpos = r["state"]["substep_joints"][sub]["qpos"]
        return _forward(qpos[8:14], bias)[0]

    prior, current = point(rows[index - 1]), point(row)
    item = state["objects"][first]
    return {
        "tick": index,
        "substep_zero_based": sub,
        "sample_age_ms": (stamp - clock[sub]) / 1e6,
        "driving": not row["hold"],
        "bilateral": bool(item["bilateral"] & (1 << sub)),
        "supported": bool(item["supported"] & (1 << sub)),
        "tcp_travel_last_10_substeps_mm": 1000 * math.dist(prior, current),
        "toward_operator_last_10_substeps_mm": 1000 * (prior[1] - current[1]),
    }


def _lift(states, key, tick):
    def height(i):
        return _centre(key, states[i]["objects"][key]["pose"])[2]

    return height(tick) - height(0)


def _timing(rows, events):
    finals = [e for e in events if e["event"] == "final"]
    clips = [e for e in events if e["event"] == "speech"]
    _require(
        [s["version"] for s in clips] == [e["version"] for e in finals] == [1, 2, 3],
        "incomplete X5 dialogue",
    )
    samples = [rows[0]["end"]] + [
        r["state"]["profile_ns"]["encoder_samples"][-1] for r in rows[1:]
    ]

    def tick(ns):
        return bisect.bisect_right(samples, ns) - 1

    speech, onset, drives = [], [], []
    for clip, e in zip(clips, finals, strict=True):
        s = tick(clip["start_ns"])
        a = tick(e["onset_ns"])
        drive = next(r for r in rows if not r["hold"] and r["owner"] == e["version"])
        _require(
            clip["start_ns"] <= e["onset_ns"] <= e["final_ns"] <= drive["begin"]
            and 0 <= s <= a < drive["step"],
            "noncausal speech or drive",
        )
        speech.append(s)
        onset.append(a)
        drives.append(drive["step"])
    return speech, onset, drives, finals


def evaluate(root: Path):
    result = {"success": False, "official_benchmark": False, "checks": {}}
    try:
        info = _json(root / "meta.json")["info"]
        key = info["task_id"]
        _check_key(key)
        _require(
            info["demo"] == key
            and info["layout_sha256"] == LAYOUT
            and info["seed"] == SEED
            and info["reset_count"] == 1
            and info["hz"] == 25
            and info["physics_hz"] == info["joint_trace_hz"] == 250
            and info["native"] is True,
            "wrong native environment",
        )
        rows = _rows(root / "states.jsonl")
        events = _rows(root / "events.jsonl")
        timeline(rows)
        speech, onset, drives, finals = _timing(rows, events)
        states = [r["state"] for r in rows]
        # Original Gallery uses the initial table and the playback boundaries.
        # Evaluate the audible packet separately in case a tick was in flight.
        anchors = list(zip([0, *speech[1:]], [d - 1 for d in drives], strict=True))
        outcome = physical(states, anchors, reverse=key == "shampoo", carry=True)
        outcome.pop("passed")
        result.update(outcome)
        result["limits"].update(
            elevated_mm=ELEVATED_MM,
            undo_min_travel_last_10_substeps_mm=MIN_TRAVEL_MM,
        )
        result["playback_steps"] = speech
        result["audible_steps"] = onset
        first, second = result["first"], result["second"]
        result["elevated"] = {k: _elevated(states, k) for k in (first, second)}
        result["undo_onset_center_lift_mm"] = _lift(states, first, onset[1])
        result["final_center_lift_mm"] = _lift(states, second, -1)
        result["undo_samples"] = {
            k: _at_speech(rows, first, finals[1][k]) for k in ("onset_ns", "final_ns")
        }
        result["profile"] = physical_timing(rows, drives, finals)
        checks = result["checks"]
        checks["continuous_grasps"] = all(
            x["continuous"] for x in result["elevated"].values()
        )
        audible = result["undo_samples"]["onset_ns"]
        checks["carrying_in_motion_at_undo"] = (
            not rows[speech[1]]["hold"]
            and not rows[speech[1]]["done"]
            and not rows[onset[1]]["hold"]
            and audible["driving"]
            and audible["bilateral"]
            and not audible["supported"]
            and audible["tcp_travel_last_10_substeps_mm"] > MIN_TRAVEL_MM
            and states[onset[1]]["objects"][first]["bilateral"].bit_count()
            >= LIMITS["bilateral_substeps"]
        )
        result["controls"] = verify_drives(rows)
        result["camera"] = verify_views(root, info, rows, first, drives)
        checks["post_release_observation"] = True
        checks["finished"] = any(e["event"] == "settled" for e in events)
        result["success"] = all(checks.values())
    except (
        ArithmeticError,
        IndexError,
        KeyError,
        TypeError,
        ValueError,
        RuntimeError,
        StopIteration,
        EOFError,
        OSError,
    ) as exc:
        result["invalid"] = str(exc) or f"Incomplete X5 data ({type(exc).__name__})"
    return result
