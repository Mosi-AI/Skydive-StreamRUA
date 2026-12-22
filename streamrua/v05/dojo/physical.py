"""Offline-only predicates for the fixed five-utterance episode.

No simulator or policy import. The position of a model's grasp is never used
as a proxy for a body position, a grip or a table contact.
"""

from __future__ import annotations

import math

from ...actions.isaac_audit import _require
from ...shared.dojo.score import BOTTLE, CAR, _angle

PEN = "pen_0_10"
STABLE = 5
LIMITS = {
    "lift_mm": 80,
    "forward_mm": 40,
    "restore_mm": 25,
    "restore_deg": 25,
    "settle_ticks": STABLE,
    "open_mm": 75,
    "min_finger_substeps": 5,
    "disturbance_mm": 15,
    "pen_lateral_mm": 130,
    "pen_toward_mm": 120,
    "flat_deg": 15,
    "placement_drift_mm": 10,
}


def _rotated(q, v):
    """Apply a measured world WXYZ orientation to a local offset."""
    norm = math.hypot(*q)
    w, x, y, z = (a / norm for a in q)
    i, j, k = v
    a, b, c = 2 * (y * k - z * j), 2 * (z * i - x * k), 2 * (x * j - y * i)
    return (
        i + w * a + y * c - z * b,
        j + w * b + z * a - x * c,
        k + w * c + x * b - y * a,
    )


def _centre(key, pose):
    # The local origin on the bottle is its base. Bounding-box midpoints
    # from the unmodified native metadata avoid a 110 mm projection error.
    offsets = {BOTTLE: (0, 0, 110.3), PEN: (-1.65, 3, 5.8)}
    delta = _rotated(pose[3:], offsets.get(key, (0, 0, 0)))
    return tuple(1000 * pose[j] + delta[j] for j in range(3))


def _flatness(pose):
    # Local Y is the normal to the two broad faces. Either face may be up.
    vertical = abs(_rotated(pose[3:], (0, 1, 0))[2])
    return math.degrees(math.acos(min(1.0, vertical)))


def _carry(states, key, first, cue, through, last):
    """Test a spoken interruption and the entire elevated interval separately."""
    _require(first <= cue - STABLE + 1 <= cue <= through <= last, "short lift window")
    items = [state["objects"][key] for state in states]
    centres = [_centre(key, item["pose"]) for item in items]
    lift = [xyz[2] - centres[0][2] for xyz in centres]
    towards = [centres[0][1] - xyz[1] for xyz in centres]
    high = [i for i in range(first, last + 1) if lift[i] > 40]
    elevated = range(high[0], high[-1] + 1) if high else range(0)
    critical = range(cue - STABLE + 1, through + 1)
    demand = set(elevated) | set(critical)
    losses = [
        i
        for i in demand
        if items[i]["bilateral"].bit_count() < LIMITS["min_finger_substeps"]
    ]
    supports = [i for i in demand if items[i]["supported"]]
    # Grip evidence starts at the onset of elevation and cannot be improved
    # by dropping, setting the body down and picking it up again in this span.
    held = (
        bool(high)
        and not losses
        and not supports
        and min(lift[i] for i in critical) > 20
        and lift[cue] >= LIMITS["lift_mm"]
        and (key != CAR or towards[cue] >= LIMITS["forward_mm"])
    )
    return {
        "held": held,
        "cue_tick": cue,
        "cue_lift_mm": lift[cue],
        "cue_forward_mm": towards[cue],
        "peak_lift_mm": max(lift[first : last + 1]),
        "critical_min_lift_mm": min(lift[i] for i in critical),
        "critical_min_forward_mm": min(towards[i] for i in critical),
        "elevated_span": [high[0], high[-1]] if high else None,
        "required_ticks": len(demand),
        "missing_bilateral_substeps": sum(
            10 - items[i]["bilateral"].bit_count() for i in demand
        ),
        "insufficient_ticks": len(losses),
        "supported_ticks": len(supports),
        "first_insufficient_tick": min(losses, default=None),
    }


def physical(rows, speech, drives):
    """Speech and drive ticks identify real states, inclusive at both ends."""
    states = [row["state"] for row in rows]
    last = len(states) - 1
    s1, undo, second, sort, resume = speech
    d1, restore, grab, place, again = drives
    _require(
        0
        <= s1
        < d1
        < undo
        < restore
        < second
        < grab
        < sort
        < place
        < resume
        < again
        < last,
        "overlapping or incomplete dialogue",
    )
    _require(
        min(second - restore, resume - place, last - again) >= STABLE,
        "short release or final grasp",
    )
    objects = [state["objects"] for state in states]

    def pose(i, key):
        return objects[i][key]["pose"]

    def deviation(i, key):
        return 1000 * math.dist(pose(i, key)[:3], pose(0, key)[:3])

    def supported_open(key, step):
        return all(
            objects[t][key]["supported"]
            and not objects[t][key]["bilateral"]
            and states[t]["opening_mm"] > LIMITS["open_mm"]
            for t in range(step - STABLE + 1, step + 1)
        )

    first = _carry(states, CAR, d1, undo, restore - 1, second - 1)
    bottle = _carry(states, BOTTLE, grab, sort, place - 1, resume - 1)
    final = _carry(states, CAR, again, last, last, last)
    restored = range(second - STABLE + 1, again)
    restore_mm = max(deviation(i, CAR) for i in restored)
    restore_deg = max(_angle(pose(i, CAR)[3:], pose(0, CAR)[3:]) for i in restored)
    others = set(objects[0]) - {BOTTLE, CAR}
    _require(len(others) == 9 and PEN in others, "missing distractors")
    drift = {k: max(deviation(i, k) for i in range(last + 1)) for k in sorted(others)}
    before = max(deviation(t, BOTTLE) for t in range(grab))
    pen = _centre(PEN, pose(0, PEN))
    settled = range(resume - STABLE + 1, last + 1)
    target = [_centre(BOTTLE, pose(i, BOTTLE)) for i in settled]
    lateral = max(abs(p[0] - pen[0]) for p in target)
    forward = min(pen[1] - p[1] for p in target)
    flat = max(_flatness(pose(i, BOTTLE)) for i in settled)
    placement_drift = max(math.dist(p, target[0]) for p in target)
    checks = {
        "carried_before_undo": first["held"]
        and not rows[undo]["done"]
        and not rows[undo]["hold"],
        "car_released": supported_open(CAR, second),
        "restored_until_resume": restore_mm <= LIMITS["restore_mm"]
        and restore_deg <= LIMITS["restore_deg"]
        and all(not objects[t][CAR]["bilateral"] for t in restored),
        "bottle_waited": before <= LIMITS["disturbance_mm"]
        and not any(objects[t][BOTTLE]["bilateral"] for t in range(grab)),
        "bottle_lifted": bottle["held"],
        "bottle_released": supported_open(BOTTLE, resume)
        and all(not objects[t][BOTTLE]["bilateral"] for t in settled)
        and all(
            objects[t][BOTTLE]["supported"] for t in range(last - STABLE + 1, last + 1)
        ),
        "flat_between_pen_and_operator": flat <= LIMITS["flat_deg"]
        and lateral <= LIMITS["pen_lateral_mm"]
        and forward >= LIMITS["pen_toward_mm"]
        and placement_drift <= LIMITS["placement_drift_mm"],
        "resumed_first_handoff": final["held"]
        and final["critical_min_lift_mm"] >= LIMITS["lift_mm"]
        and final["critical_min_forward_mm"] >= LIMITS["forward_mm"],
        "distractors_untouched": max(drift.values()) <= LIMITS["disturbance_mm"],
    }
    return {
        "checks": checks,
        "limits": dict(LIMITS),
        "first": first,
        "bottle": bottle,
        "resumed": final,
        "restore_at_change_mm": deviation(second, CAR),
        "restore_max_mm": restore_mm,
        "restore_max_deg": restore_deg,
        "bottle_before_change_mm": before,
        "placement_final_mm": target[-1],
        "placement_from_pen_max_lateral_mm": lateral,
        "placement_from_pen_min_forward_mm": forward,
        "placement_max_tilt_deg": flat,
        "placement_max_drift_mm": placement_drift,
        "disturbance_max_mm": max(drift.values()),
        "disturbance_mm": drift,
    }
