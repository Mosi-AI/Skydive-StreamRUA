"""Offline scoring of dual-arm physical records, never used to choose a motion."""

from __future__ import annotations

import math

from .score import (
    DISTURBANCE,
    EPS,
    FLOOR_ERROR,
    HZ,
    LIFT,
    SETTLE,
    SETTLE_DRIFT,
    SHAPE,
    SUBSTEPS,
    TRANSFER,
    _complete,
    _fit,
    assess,
)


def _right_complete(states):
    for i, s in enumerate(states):
        count = SUBSTEPS if i else 0
        impacts = s["inter_arm_250hz_Ns"]
        if len(impacts) != count or any(x < 0 or not math.isfinite(x) for x in impacts):
            return False
        for key in SHAPE:
            rows = s["right_impulses_250hz_Ns"][key]
            if len(rows) != count or any(
                len(row) != 2 or any(x < 0 or not math.isfinite(x) for x in row)
                for row in rows
            ):
                return False
    return True


def _view(steps, side):
    """Run the exact original eight tests on the measured load-bearing arm."""
    if side == "left":
        return steps
    result = []
    for row in steps:
        s = row["state"].copy()
        for key in ("eef", "yaw", "opening_mm", "qpos", "qvel"):
            s[key] = s["right_" + key]
        s["impulses_250hz_Ns"] = {
            key: [
                [*right, *left[2:]]
                for right, left in zip(
                    s["right_impulses_250hz_Ns"][key],
                    s["impulses_250hz_Ns"][key],
                    strict=True,
                )
            ]
            for key in SHAPE
        }
        result.append({**row, "state": s})
    return result


def _touches(states, key):
    return sum(
        max(row[:2]) > EPS
        for s in states
        for field in ("impulses_250hz_Ns", "right_impulses_250hz_Ns")
        for row in s[field][key]
    )


def _drift(states, key):
    return max(
        math.dist(s["objects"][key][:3], states[0]["objects"][key][:3]) for s in states
    )


def _carrier(states, key):
    floor = states[0]["objects"][key][2]
    support = {
        side: sum(
            min(row[:2]) > EPS
            for s in states
            if s["objects"][key][2] - floor >= TRANSFER
            for row in s[field][key]
        )
        for side, field in (
            ("left", "impulses_250hz_Ns"),
            ("right", "right_impulses_250hz_Ns"),
        )
    }
    return max(support, key=support.get), support


def _second(steps, reverse, first_carrier):
    original = [r["state"] for r in steps]
    side, support = _carrier(original, "jade")
    destination = "right" if reverse else "left"
    states = [r["state"] for r in _view(steps, side)]
    box = states[0]["bins"][destination]
    target = 3 if reverse else 2
    unused = 2 if reverse else 3
    poses = [s["objects"]["jade"] for s in states]
    heights = [p[2] - poses[0][2] for p in poses]
    air = [i for i, h in enumerate(heights) if h >= TRANSFER]
    contact = [s["impulses_250hz_Ns"]["jade"] for s in states]
    transfer = contact[air[0] : air[-1] + 1] if air else []
    impulses = [min(p[:2]) for chunk in transfer for p in chunk]
    last_touch = max(
        (i for i, s in enumerate(original) if _touches([s], "jade")),
        default=-1,
    )
    stable_start = len(states) - int(SETTLE * HZ) - 1
    settled = poses[max(0, stable_start) :]
    edge = min(_fit(p, box)[0] for p in settled)
    floor_error = max(_fit(p, box)[1] for p in settled)
    drift = max(math.dist(p[:3], poses[-1][:3]) for p in settled)
    other = {
        k: {
            "contact_substeps": _touches(original, k),
            "max_displacement_m": _drift(original, k),
        }
        for k in ("red", "violet")
    }
    checks = {
        "other_arm_lifted": side != first_carrier and max(heights) >= LIFT,
        "continuous_contact": bool(impulses) and min(impulses) > EPS,
        "release_in_other_bin": (
            bool(air)
            and air[-1] <= last_touch < stable_start
            and _fit(poses[last_touch], box)[0] >= 0
            and any(p[target] > EPS for chunk in contact for p in chunk)
            and all(p[unused] <= EPS for chunk in contact for p in chunk)
            and states[-1]["opening_mm"] >= 62
        ),
        "stable_on_floor": stable_start > 0
        and edge >= 0
        and floor_error <= FLOOR_ERROR
        and drift <= SETTLE_DRIFT,
        "red_and_violet_undisturbed": all(
            measure["contact_substeps"] == 0
            and measure["max_displacement_m"] < DISTURBANCE
            for measure in other.values()
        ),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "object": "jade",
        "destination": destination,
        "carrier": side,
        "supported_substeps": support,
        "peak_lift_m": max(heights),
        "transfer_substeps": len(impulses),
        "bilateral_substeps": sum(v > EPS for v in impulses),
        "last_finger_contact_step": states[last_touch]["step"]
        if last_touch >= 0
        else None,
        "settled_edge_clearance_m": edge,
        "settled_floor_error_m": floor_error,
        "settled_drift_m": drift,
        "other_objects": other,
    }


def evaluate(steps, events, reverse, *, team=False):
    states = [s["state"] for s in steps]
    requests = [e for e in events if e["kind"] == "request"]
    reason = {"passed": False, "dual_arm": True, "team": team}
    if len(states) < 3 or not _complete(states) or not _right_complete(states):
        return {**reason, "error": "Incomplete dual-arm physics trace"}
    if [r["version"] for r in requests] != ([1, 2, 3] if team else [1, 2]):
        return {**reason, "error": "Missing recognized instructions"}
    split = len(steps) - 1
    if team:
        stamp = requests[2].get("speech_start")
        if not stamp or not requests[1]["received"] < stamp <= requests[2]["received"]:
            return {**reason, "error": "Missing third speech interval"}
        split = max((i for i, s in enumerate(steps) if s["end"] <= stamp), default=-1)
        if split < 2 or not steps[split]["done"] or not steps[split]["hold"]:
            return {**reason, "error": "Third speech did not follow a completed motion"}
    initial = states[: split + 1]
    side, support = _carrier(initial, "red")
    score = assess(_view(steps[: split + 1], side), requests[:2], reverse)
    if "checks" not in score:
        return {**reason, **score, "supported_substeps": support}
    impacts = sum(x > EPS for s in states for x in s["inter_arm_250hz_Ns"])
    score.update(
        dual_arm=True,
        team=team,
        carrier=side,
        supported_substeps=support,
        inter_arm_contact_substeps=impacts,
    )
    score["checks"].update(
        no_arm_impacts=impacts == 0,
        both_arms_avoid_distractors=all(
            _touches(initial, key) == 0 for key in ("jade", "violet")
        ),
        both_arms_release_red=_touches(initial[-int(SETTLE * HZ) - 1 :], "red") == 0,
        violet_clear_throughout=_touches(states, "violet") == 0
        and _drift(states, "violet") < DISTURBANCE,
    )
    if team:
        score["third_speech_step"] = split
        score["second_transfer"] = _second(steps[split:], reverse, side)
        score["checks"]["second_transfer"] = score["second_transfer"]["passed"]
    score["passed"] = all(score["checks"].values())
    return score
