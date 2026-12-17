"""Offline physical acceptance of Undo and Replan, independent of control.

Positions are rigid-body reference positions, not visual centroid estimates.
Speech cues use the last completed control step at PCM playback start.
The first audible packet and ASR final have separate host timestamps.
"""

from __future__ import annotations

import math

from ...actions.isaac_audit import _integer, _number, _require, _vector
from .audit import controls

CAR, BOTTLE = "car_11_1", "shampoo_0_6"
LIMITS = {
    "lift_mm": 80,
    "carry_mm": 40,
    "stable_ticks": 5,
    "bilateral_substeps": 5,
    "restore_mm": 25,
    "restore_degrees": 25,
    "open_mm": 75,
    "disturbance_mm": 15,
}


def _angle(a, b):
    cosine = abs(sum(x * y for x, y in zip(a, b, strict=True))) / (
        math.hypot(*a) * math.hypot(*b)
    )
    return 2 * math.degrees(math.acos(min(cosine, 1.0)))


def _timeline(steps):
    baseline = steps[0]["state"]
    bodies = set(baseline["objects"])
    _require(len(bodies) == 11 and {CAR, BOTTLE} <= bodies, "incomplete native layout")
    mode = baseline.get("capture", "continuous")
    _require(mode in ("continuous", "on_request"), "unknown capture mode")
    exposure = -math.inf
    stamp = 0
    for tick, row in enumerate(steps):
        state = row["state"]
        _require(
            _integer(row["frame"]) == _integer(state["step"]) == tick
            and state["time_s"] == tick / 25
            and _integer(state["physx_step"]) == baseline["physx_step"] + 10 * tick
            and state.get("capture", "continuous") == mode
            and stamp <= _integer(row["begin"]) <= _integer(row["end"])
            and state["terminal"] is False,
            "reset, stale frame, terminal or clock discontinuity",
        )
        stamp = row["end"]
        if not tick or mode == "continuous":
            _require(_number(state["dispatcher_time"]) > exposure, "stale exposure")
            exposure = state["dispatcher_time"]
        else:
            _require(
                state["dispatcher_time"] is None
                and row["rgb"] is None
                and state["head_sha256"] is None
                and state["depth_sha256"] is None,
                "unexpected image in physical-only log",
            )
        _require(state["objects"].keys() == bodies, "changed body identities")
        for body in state["objects"].values():
            pose = _vector(body["pose"], 7)
            _require(abs(math.hypot(*pose[3:]) - 1) < 0.001, "bad quaternion")
            for key in ("bilateral", "supported"):
                _require(
                    _integer(body[key]) < (1024 if tick else 1), "bad contact samples"
                )


def _cues(steps, events):
    _require([e["step"] for e in events if e["kind"] == "reset"] == [0], "reset count")
    _require(
        [e["step"] for e in events if e["kind"] == "completed"] == [len(steps) - 1]
        and not any(e["kind"] == "abort" for e in events),
        "episode incomplete",
    )
    speech = [e for e in events if e["kind"] == "speech"]
    requests = [e for e in events if e["kind"] == "request"]
    _require(len(requests) == len(speech) == 3, "expected three spoken instructions")
    result = []
    for n, (s, r) in enumerate(zip(speech, requests, strict=True), 1):
        t = _integer(s["step"])
        _require(
            s["version"] == r["version"] == n
            and r["speech_start"] == s["started"]
            and r["source"] == "fixture"
            and isinstance(r["text"], str)
            and r["text"].strip()
            and steps[t]["end"] <= s["started"] <= s["logged"] <= r["received"]
            and t <= r["step"] < len(steps)
            and (t == len(steps) - 1 or s["started"] <= steps[t + 1]["begin"]),
            "bad speech onset or transcript",
        )
        first = next(e for e in events if e["kind"] == "dispatch" and e["version"] == n)
        _require(
            first["step"] == r["step"] and first["started"] >= r["received"],
            "missing fresh observation",
        )
        takeover = next(
            e["step"] for e in events if e["kind"] == "start" and e["version"] == n
        )
        _require(t <= r["step"] <= takeover < len(steps) - 1, "missing action takeover")
        result.append((t, takeover))
    return result


def _error(a, b):
    return 1000 * math.dist(a[:3], b[:3])


def physical(states, cues, *, reverse=False, carry=False):
    """Apply task predicates to the full physical trace (no model or IK calls)."""
    first, second = (BOTTLE, CAR) if reverse else (CAR, BOTTLE)
    (start, lift), (undo, lower), (change, next_move) = cues
    n = LIMITS["stable_ticks"]
    end = len(states) - 1
    _require(
        start == 0 <= lift < undo <= lower < change <= next_move < end
        and min(undo - lift, change - lower, end - next_move) >= n,
        "overlapping tasks",
    )
    objects = [state["objects"] for state in states]
    before = objects[0]

    def pose(t, key):
        return objects[t][key]["pose"]

    def height(t, key):
        return (pose(t, key)[2] - pose(0, key)[2]) * 1000

    def grip(t, key):
        return (
            objects[t][key]["bilateral"].bit_count() >= LIMITS["bilateral_substeps"]
            and objects[t][key]["supported"] == 0
        )

    def position_error(t):
        return _error(pose(t, first), pose(0, first))

    def angle_error(t):
        return _angle(pose(t, first)[3:], pose(0, first)[3:])

    def supported(t):
        return (
            bool(objects[t][first]["supported"]) and not objects[t][first]["bilateral"]
        )

    def contacts(ts, key):
        return sum(objects[t][key]["bilateral"].bit_count() for t in ts) / (
            10 * len(ts)
        )

    hold_first = range(undo - n + 1, lower + 1)
    release = range(change - n + 1, change + 1)
    restored = range(change - n + 1, end + 1)
    hold_second = range(end - n + 1, end + 1)
    others = sorted(set(before) - {first, second})
    disturbed = {
        key: max(_error(pose(t, key), pose(0, key)) for t in range(end + 1))
        for key in others
    }
    toward = (pose(0, first)[1] - pose(undo, first)[1]) * 1000
    before_change = max(
        _error(pose(t, second), pose(0, second)) for t in range(next_move + 1)
    )
    returned = max(map(position_error, restored))
    degrees = max(map(angle_error, restored))
    first_height = height(undo, first)
    second_height = min(height(t, second) for t in hold_second)
    checks = {
        "holding_at_undo": first_height >= LIMITS["lift_mm"]
        and all(grip(t, first) and height(t, first) > 20 for t in hold_first),
        "carry": not carry or toward >= LIMITS["carry_mm"],
        "placed_before_new_request": all(
            supported(t) and states[t]["opening_mm"] > LIMITS["open_mm"]
            for t in release
        ),
        "restore_persists": returned <= LIMITS["restore_mm"]
        and degrees <= LIMITS["restore_degrees"]
        and all(not objects[t][first]["bilateral"] for t in restored),
        "next_after_return": before_change <= LIMITS["disturbance_mm"]
        and all(not objects[t][second]["bilateral"] for t in range(next_move + 1)),
        "new_stable_grasp": second_height >= LIMITS["lift_mm"]
        and all(grip(t, second) for t in hold_second),
        "other_items": max(disturbed.values()) <= LIMITS["disturbance_mm"],
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "limits": dict(LIMITS),
        "first": first,
        "second": second,
        "carry_requested": carry,
        "speech_ticks": [start, undo, change],
        "takeover_ticks": [lift + 1, lower + 1, next_move + 1],
        "undo_lift_mm": first_height,
        "undo_toward_operator_mm": toward,
        "first_bilateral_fraction": contacts(hold_first, first),
        "first_held_ticks_required": len(hold_first),
        "restore_at_change_mm": position_error(change),
        "restore_final_mm": position_error(end),
        "restore_max_mm": returned,
        "restore_max_degrees": degrees,
        "next_before_change_mm": before_change,
        "second_min_final_lift_mm": second_height,
        "second_final_lift_mm": height(end, second),
        "second_bilateral_fraction": contacts(hold_second, second),
        "disturbance_max_mm": max(disturbed.values()),
        "other_max_mm": disturbed,
    }


def evaluate(steps, events, reverse=False, *, carry=False, pose6d=False):
    try:
        _timeline(steps)
        evidence = controls(steps, events, pose6d=pose6d)
        _require(evidence["completed"], "unfinished model MOVE")
        cues = _cues(steps, events)
        result = physical(
            [row["state"] for row in steps], cues, reverse=reverse, carry=carry
        )
        return {**result, "controls": evidence}
    except (
        KeyError,
        ValueError,
        IndexError,
        TypeError,
        StopIteration,
        ArithmeticError,
    ) as error:
        return {"passed": False, "invalid": str(error) or type(error).__name__}
