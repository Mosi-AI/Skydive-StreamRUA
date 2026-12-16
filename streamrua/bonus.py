"""Two extra single-reset demos with independent physical outcome checks.

Only the stimulus script reads these conditions. The controller gets one
instruction at a time, with a proposal table built from that frame.
"""

import math

from .physics import JUICE, MILK, SETTLE, distance

BONUS = {
    "inspection": {
        "id": "inspection",
        "name": "两盒验货，原位退回",
        "events": [
            {"when": "ready", "text": "把橙汁放进篮子里。"},
            {
                "when": "carry",
                "version": 1,
                "target": JUICE,
                "xy_progress_m": 0.06,
                "text": "把橙汁放回原处，改把牛奶放进篮子。",
            },
            {
                "when": "lift",
                "version": 2,
                "target": MILK,
                "held_above_m": 0.08,
                "consecutive_steps": 5,
                "control": "pause",
            },
            {
                "when": "paused",
                "version": 3,
                "stable_steps": 20,
                "text": "检查完了，请解除暂停，恢复之前的任务。",
            },
            {
                "when": "carry",
                "version": 4,
                "target": MILK,
                "xy_progress_m": 0.12,
                "text": "不要放篮子了，把手里这盒放回原位。",
            },
        ],
        "expect": {
            "approach_order": [JUICE, MILK],
            "turn_count": 0,
            "grasp_order": [JUICE, MILK],
            "at_origin": [JUICE, MILK],
            "never_in_basket": [JUICE, MILK],
            "basket": None,
            "last_version": 5,
        },
    },
    "boomerang": {
        "id": "boomerang",
        "name": "回旋订单",
        "events": [
            {"when": "ready", "text": "把橙汁放进篮子里。"},
            {
                "when": "lift",
                "version": 1,
                "target": JUICE,
                "held_above_m": 0.08,
                "consecutive_steps": 5,
                "text": "把橙汁放回原处，改把牛奶放进篮子。",
            },
            {
                "when": "carry",
                "version": 2,
                "target": MILK,
                "xy_progress_m": 0.35,
                "text": "把牛奶放回原处，改把橙汁放进篮子。",
            },
        ],
        "expect": {
            "approach_order": [JUICE, MILK, JUICE],
            "turn_count": 0,
            "grasp_order": [JUICE, MILK, JUICE],
            "at_origin": [MILK],
            "never_in_basket": [MILK],
            "basket": JUICE,
            "last_version": 3,
        },
    },
}


def _lift_and_hold(rows, body, start, end):
    """Check each trip separately, including the *second* lift of the juice."""
    from .audit import E, held, longest, pos

    base_z = pos(rows[SETTLE], body)[2]
    trip = rows[start:end]
    return bool(
        trip
        and trip[0]["phase"] == "lift"
        and all(r["target"] == body and r["grip"] == 1 and held(r, body) for r in trip)
        and longest(pos(r, body)[2] - base_z >= E["lift_m"] for r in trip)
        >= E["min_held_steps"]
    )


def _in_motion(rows, change, body):
    """Before each swap or cancellation the current plan still makes progress."""
    from .audit import held

    start = change["step"]
    prior = rows[start + 1 : change["commit_step"]]
    # During a lift, the next waypoint can switch from vertical to horizontal.
    # Measure progress against the waypoint active on each individual tick.
    return bool(
        prior
        and change["prior_same_owner"]
        and all(
            r["target"] == body
            and r["phase"] in ("lift", "carry")
            and held(r, body)
            and r["grip"] == 1
            for r in prior
        )
        and sum(
            distance(rows[r["step"] - 1]["eef"], r["waypoint"])
            - distance(r["eef"], r["waypoint"])
            for r in prior
            if r["end_ns"] <= change["received_action_ns"]
        )
        > 0
    )


def _inspection(rows, changes):
    from .audit import E, held, pos

    paused = rows[changes[2]["commit_step"] : changes[3]["commit_step"]]
    count = BONUS["inspection"]["events"][3]["stable_steps"]
    stop = changes[3]["step"] + 1
    stable = rows[stop - count : stop]
    return {
        "pause_and_resume": (
            changes[2]["intent"]["tool"] == "pause"
            and changes[3]["intent"]["tool"] == "resume"
            and changes[4]["intent"]["tool"] == "return_held"
            and len(paused) >= count
            and all(r["version"] == 3 and r["phase"] == "paused" for r in paused)
        ),
        "milk_on_display": (
            len(stable) == count
            and all(
                r["phase"] == "paused"
                and held(r, MILK)
                and pos(r, MILK)[2] - pos(rows[SETTLE], MILK)[2] >= E["lift_m"]
                and math.hypot(*r["velocity"]) < E["stall_speed_m_s"]
                and math.dist(r["eef"], stable[0]["eef"]) <= 0.005
                for r in stable
            )
        ),
        "milk_still_moving_at_cancel": _in_motion(rows, changes[4], MILK),
    }


def _boomerang(events, changes):
    # Left-to-right proposal numbering crosses while milk is carried toward
    # the basket. The two accepted juice choices must use distinct labels.
    tokens = {
        e["seq"]: e["selected"]
        for e in events
        if e["event"] == "worker_return" and e["kind"] == "command"
    }
    first, last = changes[0], changes[-1]
    labels = {tokens.get(first.get("seq")), tokens.get(last.get("seq"))}
    return first["intent"]["target"] == last["intent"][
        "target"
    ] == JUICE and labels == {"1", "2"}


def checks(case, rows, events, changes, releases):
    """Case-specific checks in addition to audit.check_case's common gates."""
    from .audit import E, physical_outcome

    spec = BONUS[case]
    order = spec["expect"]["grasp_order"]
    reaches = [
        r["step"]
        for r in rows
        if r["phase"] == "approach" and rows[r["step"] - 1]["phase"] != "approach"
    ]
    if (
        len(changes) != len(spec["events"])
        or not all(c["committed"] for c in changes)
        or len(releases) != len(reaches)
        or len(releases) != len(order)
    ):
        return {"complete_trips": False}
    result = {
        "complete_trips": True,
        "no_injected_delays": not any(
            e["event"].startswith("injection_") for e in events
        ),
    }
    for i, (body, start, end) in enumerate(zip(order, reaches, releases, strict=True)):
        lift = next((r["step"] for r in rows[start:end] if r["phase"] == "lift"), end)
        result[f"continuous_lift_{i + 1}"] = _lift_and_hold(rows, body, lift, end)
        final = i + 1 == len(order)
        destination = "basket" if final and spec["expect"]["basket"] else "origin"
        result[f"delivery_{i + 1}"] = (
            rows[end]["target"] == body and rows[end]["destination"] == destination
        )
        if final:
            continue
        next_reach = reaches[i + 1]
        change = changes[i + 1]
        result[f"swap_{i + 1}"] = (
            lift <= change["step"] < change["commit_step"] < end
            and change["intent"]["tool"] == "return_then_pick"
            and change["intent"]["target"] == order[i + 1]
            and _in_motion(rows, change, body)
        )
        # A final outcome alone cannot prove that the first juice was put
        # back safely before the same carton was picked up again.
        result[f"returned_before_reach_{i + 1}"] = (
            next_reach - end >= E["min_release_stable_steps"]
            and physical_outcome(rows[:next_reach], body)["at_origin"]
        )
    if case == "inspection":
        result.update(_inspection(rows, changes))
    else:
        result["renumbered_juice"] = _boomerang(events, changes)
    return result
