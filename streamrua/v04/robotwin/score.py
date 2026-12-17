"""Offline checks for load-bearing contact, redirection and stable release."""

from __future__ import annotations

import itertools
import math

# Fixed before collection. All physical distances are measured, never commands.
EPS = 1e-6
HZ = 10
SUBSTEPS = 25
HALF = 0.025
LIFT = 0.060
TRANSFER = 0.020
DISTURBANCE = 0.005
TURN_DELTA = 0.0001
SETTLE = 0.5
SETTLE_DRIFT = 0.0015
FLOOR_ERROR = 0.003
SHAPE = ("red", "jade", "violet")


def _extent(pose):
    """World component extents of the *collision* cube at measured orientation."""
    w, x, y, z = pose[3:]
    rows = (
        (1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
        (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
        (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)),
    )
    return tuple(HALF * sum(map(abs, row)) for row in rows)


def _fit(pose, box):
    dx, dy, h = _extent(pose)
    margins = [
        half - abs(position - center) - radius
        for position, center, half, radius in zip(
            pose, box["center_xy_m"], box["inner_half_xy_m"], (dx, dy)
        )
    ]
    return min(margins), abs(pose[2] - h - box["floor_m"])


def _motion(states, takeover):
    xyz = [s["eef"] for s in states]
    v = [
        [HZ * (b - a) for a, b in zip(left, right)]
        for left, right in itertools.pairwise(xyz)
    ]
    yaw = [s["yaw"] for s in states]
    return {
        "peak_speed_m_s": max(math.hypot(*row) for row in v),
        "max_delta_v_m_s": max(math.dist(a, b) for a, b in itertools.pairwise(v)),
        "takeover_delta_v_m_s": math.dist(v[takeover - 2], v[takeover - 1]),
        "max_delta_yaw_deg": max(
            abs(math.remainder(b - a, 360)) for a, b in itertools.pairwise(yaw)
        ),
        "max_joint_step_rad": max(
            abs(b - a)
            for before, after in itertools.pairwise(states)
            for a, b in zip(before["qpos"][:7], after["qpos"][:7])
        ),
    }


def _complete(states):
    for step, state in enumerate(states):
        samples = state["impulses_250hz_Ns"]
        if (
            state["step"] != step
            or state["physics_steps"] != step * SUBSTEPS
            or not math.isclose(state["time_s"], step / HZ)
            or state["bins"] != states[0]["bins"]
            or state["terminal"]
        ):
            return False
        for name in SHAPE:
            if (
                len(state["objects"][name]) != 7
                or not all(map(math.isfinite, state["objects"][name]))
                or len(samples[name]) != (SUBSTEPS if step else 0)
                or any(
                    len(row) != 4 or any(v < 0 or not math.isfinite(v) for v in row)
                    for row in samples[name]
                )
            ):
                return False
    return True


def assess(steps: list[dict], events: list[dict], reverse: bool) -> dict:
    """Score only a complete two-request trial. No simulator imports required."""
    destination = "left" if reverse else "right"
    expected_sign = 1 if reverse else -1
    states = [row["state"] for row in steps]
    requests = [e for e in events if e["kind"] == "request"]
    reason = {"passed": False, "destination": destination}
    if len(states) < 3 or not _complete(states):
        return {**reason, "error": "Incomplete physics trace"}
    if [r["version"] for r in requests] != [1, 2]:
        return {**reason, "error": "Expected exactly two recognized instructions"}
    revised = requests[-1]
    speech_ns = revised.get("speech_start")
    if not speech_ns or speech_ns > revised["received"]:
        return {**reason, "error": "Missing speech interval"}
    onset = max(
        (i for i, row in enumerate(steps) if row["end"] <= speech_ns), default=-1
    )
    accepted = revised["step"]
    takeover = next(
        (i for i, row in enumerate(steps) if row["owner"] == 2 and not row["hold"]), -1
    )
    if not 0 < onset <= accepted < takeover < len(states):
        return {
            **reason,
            "error": "No measured in-episode handover",
            "speech_step": onset,
            "accepted_step": accepted,
            "takeover_step": takeover,
        }

    poses = [s["objects"]["red"] for s in states]
    lift = [p[2] - poses[0][2] for p in poses]
    # From the first 2 cm of clearance until the final descent through 2 cm,
    # check every 4 ms physics step, including all waiting and handover ticks.
    airborne = [i for i, value in enumerate(lift) if value >= TRANSFER]
    if not airborne:
        return {**reason, "error": "No lift", "peak_lift_m": max(lift)}
    first, last = airborne[0], airborne[-1]
    contact = [s["impulses_250hz_Ns"]["red"] for s in states]
    samples = [row for chunk in contact[first : last + 1] for row in chunk]
    bilateral = [min(row[:2]) for row in samples]
    missing = sum(x <= EPS for x in bilateral)
    reference = [a - b for a, b in zip(poses[first][:3], states[first]["eef"])]
    drift = max(
        math.dist(reference, [a - b for a, b in zip(poses[i][:3], states[i]["eef"])])
        for i in airborne
    )
    signed = [expected_sign * (p[0] - poses[0][0]) for p in poses]
    tcp = [expected_sign * s["eef"][0] for s in states]
    turn = next(
        (
            i
            for i in range(takeover + 1, last + 1)
            if min(tcp[i] - tcp[i - 1], tcp[i - 1] - tcp[i - 2]) > TURN_DELTA
            and min(signed[i] - signed[i - 1], signed[i - 1] - signed[i - 2])
            > TURN_DELTA
        ),
        None,
    )
    goal = states[0]["bins"][destination]
    dest_index = 2 if reverse else 3
    other_index = 3 if reverse else 2
    reached = next(
        (i for i in range(takeover, last + 1) if _fit(poses[i], goal)[0] >= 0),
        None,
    )
    # Only a release into the bin counts. A later push of a dropped cube fails.
    last_touch = max(
        (
            i
            for i, chunk in enumerate(contact)
            if any(max(point[:2]) > EPS for point in chunk)
        ),
        default=-1,
    )
    bin_contacts = [
        i
        for i in range(takeover, len(states))
        if any(point[dest_index] > EPS for point in contact[i])
    ]
    unused_bin_ticks = sum(
        any(point[other_index] > EPS for point in chunk) for chunk in contact
    )
    stable_start = len(states) - int(SETTLE * HZ) - 1
    fits = [_fit(p, goal) for p in poses[stable_start:]]
    edge = min(f[0] for f in fits)
    floor_error = max(f[1] for f in fits)
    movement = max(math.dist(p[:3], poses[-1][:3]) for p in poses[stable_start:])
    interference = {
        name: {
            "max_displacement_m": max(
                math.dist(s["objects"][name][:3], states[0]["objects"][name][:3])
                for s in states
            ),
            "finger_contact_substeps": sum(
                max(point[:2]) > EPS
                for s in states
                for point in s["impulses_250hz_Ns"][name]
            ),
        }
        for name in SHAPE
        if name != "red"
    }
    checks = {
        "edit_while_lifted": (
            first < onset <= accepted < takeover <= last
            and min(lift[onset], lift[accepted], lift[takeover]) >= LIFT
        ),
        "carrying_at_speech": (
            signed[onset] < -0.005
            and signed[onset] - signed[onset - 1] < -TURN_DELTA
            and tcp[onset] - tcp[onset - 1] < -TURN_DELTA
        ),
        "carrying_at_recognition": (
            signed[accepted] - signed[accepted - 1] < -TURN_DELTA
            and tcp[accepted] - tcp[accepted - 1] < -TURN_DELTA
        ),
        "continuous_contact": missing == 0,
        "redirected_while_gripping": turn is not None
        and reached is not None
        and turn <= reached,
        "release_in_revised_bin": (
            reached is not None
            and reached <= last_touch < stable_start
            and bool(bin_contacts)
            and unused_bin_ticks == 0
            and _fit(poses[last_touch], goal)[0] >= 0
            and states[-1]["opening_mm"] >= 62
        ),
        "stable_on_floor": edge >= 0
        and floor_error <= FLOOR_ERROR
        and movement <= SETTLE_DRIFT,
        "other_objects_undisturbed": all(
            x["max_displacement_m"] < DISTURBANCE and x["finger_contact_substeps"] == 0
            for x in interference.values()
        ),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "object": "red",
        "destination": destination,
        "speech_step": onset,
        "accepted_step": accepted,
        "takeover_step": takeover,
        "turn_step": turn,
        "turn_ms": (steps[turn]["end"] - revised["received"]) / 1e6 if turn else None,
        "peak_lift_m": max(lift),
        "lift_at_speech_m": lift[onset],
        "lift_at_acceptance_m": lift[accepted],
        "lift_at_takeover_m": lift[takeover],
        "old_direction_travel_m": -min(signed[:takeover]),
        "bilateral_substeps": len(samples) - missing,
        "transfer_substeps": len(samples),
        "min_finger_impulse_Ns": min(bilateral),
        "transfer_step_interval": [first, last],
        "max_relative_drift_m": drift,
        "entry_step": reached,
        "last_finger_contact_step": last_touch,
        "first_bin_contact_step": bin_contacts[0] if bin_contacts else None,
        "unused_bin_contact_ticks": unused_bin_ticks,
        "opening_mm": states[-1]["opening_mm"],
        "settled_edge_clearance_m": edge,
        "settled_floor_error_m": floor_error,
        "settled_drift_m": movement,
        "other_objects": interference,
        "motion": _motion(states, takeover),
        "thresholds": {
            "speech_lift_m": LIFT,
            "contact_interval_lift_m": TRANSFER,
            "min_impulse_each_Ns": EPS,
            "max_disturbance_m": DISTURBANCE,
            "min_directional_motion_m_per_tick": TURN_DELTA,
            "stable_sim_s": SETTLE,
            "max_settle_drift_m": SETTLE_DRIFT,
            "max_floor_error_m": FLOOR_ERROR,
        },
    }
