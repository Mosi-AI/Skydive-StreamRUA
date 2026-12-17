"""Recheck native General Pickup from recorded poses without importing Isaac."""

from __future__ import annotations

import math

from .isaac_protocol import check_action


def _expect(condition, reason):
    if not condition:
        raise ValueError("Native RoboDojo " + reason)


def validate(steps, score, expected):
    initial = steps[0]["state"]
    final = steps[-1]["state"]
    original = initial["reward_target"]
    target = initial["objects"][expected]["name"]
    _expect(
        original.startswith("car_") and len(initial["objects"]) == 11, "initial scene"
    )
    _expect(1 < len(steps) <= 201 and initial["step"] == 0, "action count")
    names = {key: value["name"] for key, value in initial["objects"].items()}
    peaks = dict.fromkeys(names.values(), 0.0)
    _expect(len(peaks) == 11 and original in peaks, "duplicate object names")
    _expect(
        {names[k].split("_", 1)[0] for k in "AB"} == {"shampoo", "car"},
        "selectable objects",
    )
    bound = None
    last = None
    previous = None
    for i, row in enumerate(steps):
        state = row["state"]
        _expect(
            state["step"] == i
            and state["physx_step"] == initial["physx_step"] + i * 10,
            "substep mismatch",
        )
        _expect(
            state["sim_time"] == i / 25
            and math.isfinite(state["dispatcher_time"])
            and state["dispatcher_time"] != previous,
            "clock discontinuity",
        )
        previous = state["dispatcher_time"]
        if i != len(steps) - 1:
            _expect(
                not state["terminal"] and state["success"] is None,
                "continued past termination",
            )
        if i:
            cmd = state["action"]
            line = row["line"]
            _expect(cmd["line"] == line, "recorded joint command owner")
            check_action(cmd["joint_targets"])
            if line == "HOLD":
                _expect(last == cmd["joint_targets"], "HOLD changed commanded joints")
            last = cmd["joint_targets"]
            if line.startswith("GRASP ") and bound is None:
                bound = names[line.split()[1]]
                _expect(
                    cmd["bind_grasp"] == bound.split("_", 1)[0],
                    "binding disagrees with model",
                )
            else:
                _expect(cmd["bind_grasp"] is None, "out-of-order goal change")
        _expect(
            state["reward_target"] == (bound or original), "unexpected reward binding"
        )
        _expect(state["objects"].keys() == names.keys(), "objects changed")
        for key, obj in state["objects"].items():
            dz = obj["pos"][2] - initial["objects"][key]["pos"][2]
            _expect(
                obj["name"] == names[key] and dz == obj["dz"],
                "object identity or lift changed",
            )
            peaks[names[key]] = max(peaks[names[key]], dz)
        for k in ("A", "B"):
            distance = math.dist(state["eef"], state["waypoints"][k])
            _expect(
                math.isclose(distance, state["distances"][k], abs_tol=1e-9),
                "waypoint distance",
            )
    height = final["objects"][expected]["dz"]
    other = max(v for n, v in peaks.items() if n != target)
    success = bool(final["terminal"] and final["success"] is True)
    physical = {
        "passed": success and bound == target and height > 0.10 and other <= 0.05,
        "native": True,
        "target": expected,
        "object": target.split("_", 1)[0],
        "lift_m": height,
        "peak_lift_m": peaks[target],
        "other_peak_lift_m": other,
        "peak_by_object_m": peaks,
        "original_target": target == original,
        "reward_rebound": bound != original,
        "reward_target": bound,
        "terminal": final["terminal"],
        "native_success": final["success"],
        "benchmark_score": False,
    }
    _expect(score == physical, "score differs from measured lift or evaluator")
