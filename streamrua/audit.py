"""Independent measurements from observed states, clocks and accepted model results."""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .physics import CARTONS, HZ, JUICE, MILK, SETTLE
from .scenarios import CASES, LONG_TAKES, PLAN, stimuli
from .story import checks as story_checks

E = PLAN["evidence"]
FIRST = SETTLE + 1


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def quantile(values, p):
    x = sorted(values)
    return x[math.ceil(p * len(x)) - 1] if x else None


def stats(values):
    vals = list(values)

    def finite(x):
        return x if x is None or math.isfinite(x) else "inf"

    return dict(
        n=len(vals),
        p50=finite(quantile(vals, 0.5)),
        p95=finite(quantile(vals, 0.95)),
        max=finite(max(vals, default=None)),
    )


def groups(values):
    return [v for v, _ in itertools.groupby(values)]


def longest(bits):
    return max((len(list(g)) for yes, g in itertools.groupby(bits) if yes), default=0)


def pos(row, obj):
    return row["objects"][obj]["pos"]


def xy(row, obj):
    return math.dist(row["eef"][:2], pos(row, obj)[:2])


def held(r, k):
    c = r["contacts"][k]
    return c["left_pad"] and c["right_pad"] and c["grasp"]


def gaps(rows):
    return [(b["begin_ns"] - a["begin_ns"]) / 1e6 for a, b in zip(rows, rows[1:])]


def physical_outcome(rows, name):
    base = pos(rows[SETTLE], name)
    active = rows[SETTLE:]
    heights = [pos(r, name)[2] - base[2] if held(r, name) else 0.0 for r in active]
    elevated = longest(h >= E["lift_m"] for h in heights)
    tail = active[-E["min_release_stable_steps"] :]

    def c(r):
        return r["contacts"][name]

    free = len(tail) == E["min_release_stable_steps"] and not any(
        c(r)["any_gripper"] for r in tail
    )
    xyerr = max(math.dist(pos(r, name)[:2], base[:2]) for r in tail)
    zerr = max(abs(pos(r, name)[2] - base[2]) for r in tail)

    # Local +Z is not the long axis of these assets. Carry the initial world up
    # vector into the object frame, then compare it with world up after placement.
    def rotation(r):
        return Rotation.from_quat(r["objects"][name]["quat_xyzw"])

    axis = rotation(rows[SETTLE]).inv().apply([0.0, 0.0, 1.0])
    tilt = max(
        math.degrees(math.acos(np.clip(rotation(r).apply(axis)[2], -1, 1)))
        for r in tail
    )
    drift = max(math.dist(pos(r, name), pos(tail[0], name)) for r in tail)
    moved = max(math.dist(pos(r, name), base) for r in active)
    return dict(
        max_displacement_m=moved,
        untouched=not any(c(r)["any_gripper"] for r in active)
        and moved < E["untouched_max_displacement_m"],
        lift_peak_m=max(heights),
        held_steps=elevated,
        lift_ok=elevated >= E["min_held_steps"],
        release_free=free,
        stable_in_basket=free and all(c(r)["in_basket"] for r in tail),
        ever_in_basket=any(c(r)["in_basket"] for r in active),
        origin_xy_m=xyerr,
        origin_z_m=zerr,
        tilt_deg=tilt,
        drift_m=drift,
        at_origin=free
        and xyerr <= E["origin_xy_tolerance_m"]
        and zerr <= E["origin_height_tolerance_m"]
        and tilt <= 5.0
        and drift < 0.001
        and all(c(r)["on_table"] for r in tail),
    )


def trajectory(rows):
    if not rows:
        return {}
    v = np.array([r["velocity"] for r in rows])
    norm = np.linalg.norm(v, axis=1)
    mask = (norm[1:] >= E["stall_speed_m_s"]) & (norm[:-1] >= E["stall_speed_m_s"])
    unit = v / np.maximum(1.0e-12, norm[:, None])
    angles = np.rad2deg(np.arccos(np.clip((unit[:-1] * unit[1:]).sum(axis=1), -1, 1)))
    return dict(
        start=rows[0]["step"],
        end=rows[-1]["step"],
        min_speed=float(min(norm)),
        max_speed=float(max(norm)),
        max_acceleration=max(math.hypot(*x["acceleration"]) for x in rows),
        max_jerk=max(math.hypot(*x["jerk"]) for x in rows),
        max_turn_deg=float(max(angles[mask], default=0.0)),
    )


def stalls(rows):
    # Include genuine travel and every pending reversible tick. Report commanded dwell
    # at grasp, support, and release separately from active translation.
    findings = []
    slow = 0
    for r in rows:
        phase = r["phase"]
        travel = phase in (
            "approach",
            "descend",
            "lift",
            "carry",
            "lower",
            "clear",
            "retreat",
        )
        tol = {"approach": 0.003, "lift": 0.006, "carry": 0.006, "retreat": 0.003}.get(
            phase, 0.005
        )
        moving = travel and (r["pending"] or math.dist(r["eef"], r["waypoint"]) >= tol)
        slow = (
            slow + 1
            if moving and math.hypot(*r["velocity"]) < E["stall_speed_m_s"]
            else 0
        )
        if slow == E["stall_consecutive_intervals"]:
            findings.append(r["step"] - slow + 1)
    return findings


def timeline(rows, events):
    handoffs = {x["version"]: x for x in events if x["event"] == "handover"}
    outputs = {x["seq"]: x for x in events if x["event"] == "worker_return"}
    receipts = {x["seq"]: x for x in events if x["event"] == "receipt"}
    queue = {x["seq"]: x for x in events if x["event"] == "queued"}
    assigned = {x["seq"]: x for x in events if x["event"] == "assigned"}
    changes = []
    for cmd in (x for x in events if x["event"] == "command"):
        v = cmd["version"]
        s = cmd["step"]
        t0 = cmd["received_ns"]
        change = dict(
            version=v,
            step=s,
            received_ns=t0,
            input_sha256=rows[s]["rgb_sha256"],
            state_sha256=rows[s]["state_sha256"],
            committed=False,
            turn_ms=None,
        )
        changes.append(change)
        if v not in handoffs:
            continue
        h = handoffs[v]
        k = h["step"] + 1
        if k >= len(rows):
            continue
        c = rows[k]
        change.update(
            committed=True,
            commit_step=k,
            commit_ns=c["begin_ns"],
            handover_ms=(c["begin_ns"] - t0) / 1e6,
            validation_ns=h["validation_ns"],
            intent=h["intent"],
        )
        seq = h["seq"]
        if seq is None:
            continue
        w = outputs[seq]
        receipt = receipts[seq]["received_ns"]
        start, end = w["forward_start_ns"], w["forward_end_ns"]
        inside = [
            r["step"]
            for r in rows[s + 1 : k]
            if start <= r["begin_ns"] and r["end_ns"] <= end
        ]
        old = rows[s]["target"]
        new = c["target"]
        old_progress = None
        prior = rows[s + 1 : k]
        during = [r for r in prior if r["end_ns"] <= receipt]
        if old:
            old_progress = xy(rows[s], old) - xy(during[-1] if during else rows[s], old)
        turn = None
        if old and new and old != new and c["phase"] == "approach":
            for i in range(k, len(rows)):
                if rows[i]["version"] != v or rows[i]["phase"] != "approach":
                    break
                if xy(rows[i - 1], new) - xy(rows[i], new) > 0.001 and xy(
                    rows[i], old
                ) > xy(rows[i - 1], old):
                    turn = i
                    break
        stop = min(len(rows), (turn or k) + 6)
        window = rows[s:stop]
        gap = gaps(window)
        change.update(
            seq=seq,
            queued_ns=queue[seq]["queued_ns"],
            assigned_ns=assigned[seq]["assigned_ns"],
            snapshot_ns=w["render_ns"],
            forward_start_ns=start,
            forward_end_ns=end,
            returned_ns=w["returned_ns"],
            received_action_ns=receipt,
            queue_ms=(assigned[seq]["assigned_ns"] - queue[seq]["queued_ns"]) / 1e6,
            frame_ms=(w["render_ns"] - t0) / 1e6,
            forward_ms=(end - start) / 1e6,
            worker=w["worker"],
            returned_ms=(w["returned_ns"] - t0) / 1e6,
            ready_to_commit_ms=(c["begin_ns"] - w["returned_ns"]) / 1e6,
            receipt_to_commit_ms=(c["begin_ns"] - receipt) / 1e6,
            steps_in_forward=inside,
            prior_steps=len(prior),
            turn_step=turn,
            turn_ns=rows[turn]["end_ns"] if turn else None,
            turn_ms=(rows[turn]["end_ns"] - t0) / 1e6 if turn else None,
            control_gaps_ms=gap,
            window=trajectory(window),
            old_progress_before_receipt_m=old_progress,
            extra_old_m=xy(rows[s], old)
            - min(xy(r, old) for r in rows[s : (turn or k) + 1])
            if old
            else None,
            old_at_handover_m=xy(rows[s], old) - xy(rows[k - 1], old) if old else None,
            prior_same_owner=all(r["version"] == cmd["active"] for r in prior),
            prior_phases=groups(r["phase"] for r in prior),
        )
    return changes


def arm_ownership(rows, events):
    """Independently bind each servo step to the exact accepted program line."""
    from .program import parse

    errors, lines = [], {}
    commands = {e["version"]: e["at_ns"] for e in events if e["event"] == "command"}
    hands = {e["step"] + 1: e for e in events if e["event"] == "handover"}
    for e in events:
        if e["event"] != "arm_call":
            continue
        key = e["seq"], e["index"]
        try:
            valid = (
                key not in lines
                and e["kind"] == "command"
                and parse(e["text"]).data() == e["call"]
                and e["decoded_ns"] <= e["at_ns"]
            )
        except ValueError:
            valid = False
        if not valid:
            errors.append([e["step"], "invalid_arm_call"])
        lines[key] = e

    program = waypoint = None
    running = False
    index, grip = -1, -1
    for r in rows[FIRST:]:
        k = r["step"]
        if k in hands:
            h = hands[k]
            tool = h["intent"]["tool"]
            running = tool not in ("ask", "pause")
            if running and tool != "resume":
                program, index, waypoint = h, -1, None
        source = r.get("arm")
        if r["phase"] in ("paused", "clarifying", "boundary"):
            if source or grip != r["grip"] or grip != r["action"][-1]:
                errors.append([k, "hold_changed_grip_or_source"])
            continue
        if not running or not program or not source or source["seq"] != program["seq"]:
            errors.append([k, "obsolete_or_missing_program"])
            continue
        n = source["index"]
        line = lines.get((source["seq"], n))
        if (
            not line
            or n < 0
            or n not in (index, index + 1)
            or line["version"] != program["version"]
            or line["call"] != source["call"]
            or line["at_ns"] > r["begin_ns"]
            or (not n and line["at_ns"] > program["validation_ns"])
            or (
                r["requested"] > r["version"]
                and line["at_ns"] > commands.get(r["version"] + 1, -1)
            )
        ):
            errors.append([k, "unavailable_arm_call"])
            continue
        index = n
        call = line["call"]
        if call["op"] == "goto":
            waypoint = [x / 1000 for x in call["xyz_mm"]]
        elif call["op"] in ("close", "open"):
            grip = 1 if call["op"] == "close" else -1
        else:
            errors.append([k, "motion_from_end"])
        if waypoint != r["waypoint"] or grip != r["grip"] or grip != r["action"][-1]:
            errors.append([k, "modified_arm_call"])
    return errors


def ownership(rows, events):
    errors = []
    approved = {x["step"] + 1: x for x in events if x["event"] == "handover"}
    cmds = [x for x in events if x["event"] == "command"]
    outputs = {x["seq"]: x for x in events if x["event"] == "worker_return"}
    receipts = {x["seq"]: x for x in events if x["event"] == "receipt"}
    discarded = {x["seq"] for x in events if x["event"] == "discard"}
    owner = 0
    for r in rows[FIRST:]:
        k = r["step"]
        latest = max(
            (c["version"] for c in cmds if c["at_ns"] <= r["begin_ns"]), default=0
        )
        if r["requested"] != latest:
            errors.append([k, "request"])
        if k in approved:
            a = approved[k]
            v = a["version"]
            if v != latest or v <= owner or a["previous"] != owner:
                errors.append([k, "stale"])
            owner = v
            seq = a["seq"]
            if seq is None:
                if a["intent"]["tool"] != "pause" or cmds[v - 1]["control"] != "pause":
                    errors.append([k, "no_model"])
            elif (
                seq in discarded
                or seq not in receipts
                or seq not in outputs
                or outputs[seq]["version"] != v
                or outputs[seq]["kind"] != "command"
                or not (
                    outputs[seq]["returned_ns"]
                    <= receipts[seq]["received_ns"]
                    <= a["validation_ns"]
                    <= a["at_ns"]
                    <= r["begin_ns"]
                )
            ):
                errors.append([k, "early_or_invalid"])
        if owner != r["version"] or not owner:
            errors.append([k, "old_or_unapproved"])
        if (
            owner != latest
            and r["phase"] in ("grip", "release")
            and rows[k - 1]["phase"] != r["phase"]
        ):
            errors.append([k, "irreversible"])
    if any("arm" in r for r in rows) or any(e["event"] == "arm_call" for e in events):
        errors.extend(arm_ownership(rows, events))
    return errors


def check_case(case, rows, events, changes, outcome, mode):
    name = "D01" if case in ("D10", "D01-late", "cut") else case
    expect = (
        LONG_TAKES[name]["expect"]
        if name in LONG_TAKES
        else CASES.get(name, {}).get("expect", {})
    )
    result = {}
    cmd = [e for e in events if e["event"] == "command"]
    active = [h["version"] for h in events if h["event"] == "handover"]
    movement = rows[FIRST:]
    approach = groups(x["target"] for x in movement if x["phase"] == "approach")
    grasps = [
        r["target"]
        for r in movement
        if r["phase"] == "grip" and rows[r["step"] - 1]["phase"] != "grip"
    ]
    releases = [
        r["step"]
        for r in movement
        if r["phase"] == "release" and rows[r["step"] - 1]["phase"] != "release"
    ]
    expected = expect.get("basket", JUICE if case == "straight" else None)
    if case == "live":
        expected = next(
            (
                r["target"]
                for r in reversed(movement)
                if r["phase"] == "release" and r["destination"] == "basket"
            ),
            None,
        )
    actual = [o for o in CARTONS if outcome[o]["stable_in_basket"]]
    result["basket"] = actual == ([expected] if expected else [])
    result["physical_lift"] = bool(grasps) and all(
        outcome[o]["lift_ok"] for o in grasps
    )
    result["release_count"] = len(releases) == len(grasps)
    result["supported"] = all(
        rows[i - 1]["contacts"][rows[i]["target"]][
            "on_table" if rows[i]["destination"] == "origin" else "on_basket"
        ]
        for i in releases
    )
    result["only_intended"] = all(
        outcome[k]["untouched"] for k in expect.get("untouched", [])
    )
    result["origin"] = all(outcome[k]["at_origin"] for k in expect.get("at_origin", []))
    result["never_in_basket"] = all(
        not outcome[k]["ever_in_basket"] for k in expect.get("never_in_basket", [])
    )
    if "approach_order" in expect:
        result["approach_order"] = approach == expect["approach_order"]
        result["turns"] = sum(c["turn_ms"] is not None for c in changes) == expect.get(
            "turn_count", 1
        )
    if "grasp_order" in expect:
        result["grasp_order"] = grasps == expect["grasp_order"]
    if "grasp_count" in expect:
        result["grasp_count"] = len(grasps) == expect["grasp_count"]
    if "last_version" in expect:
        result["last_version"] = active[-1:] == [expect["last_version"]]
    if case != "live":
        required = stimuli(case)[0]
        result["all_commands"] = len(cmd) == len(required) and all(
            c["text"] == s.get("text", c["text"])
            and c["version"] == i
            and c["control"] == s.get("control", "text")
            for i, (c, s) in enumerate(zip(cmd, required), 1)
        )
        result["owners"] = active == expect.get(
            "active_order", list(range(1, len(required) + 1))
        )
        for i, (c, s) in enumerate(zip(cmd, required), 1):
            step = c["step"]
            phase = s["when"]
            if phase not in ("carry", "approach", "lift"):
                continue
            current = rows[step]
            start = step
            while (
                start > SETTLE
                and rows[start]["phase"] == phase
                and rows[start]["version"] == s["version"]
            ):
                start -= 1
            result[f"trigger_{i}"] = (
                current["phase"] == phase and current["version"] == s["version"]
            )
            if phase == "lift":
                obj = current["target"]
                result["high_before_revision"] = all(
                    held(r, obj)
                    and pos(r, obj)[2] - pos(rows[SETTLE], obj)[2] >= s["held_above_m"]
                    for r in rows[step + 1 - s["consecutive_steps"] : step + 1]
                )
            else:

                def d(r, current=current):
                    return math.dist(r["eef"][:2], current["waypoint"][:2])

                result[f"distance_{i}"] = d(rows[start]) - d(current) >= s.get(
                    "xy_progress_m", -1.0
                ) and d(current) <= s.get("xy_remaining_at_most_m", 1.0)
    if name in ("D01", "D02", "D07", "D09") and mode != "serial-1":
        result["continued"] = len(changes) > 1 and all(
            c.get("prior_same_owner")
            and (c.get("old_progress_before_receipt_m") or 0) > 0
            and c["prior_phases"] in (["approach"], ["approach", "descend"])
            for c in changes[1:]
        )
        result["forward_overlap"] = all(
            bool(x.get("steps_in_forward")) for x in changes[1:]
        )
        result["turned"] = len(changes) > 1 and all(
            x["turn_ms"] is not None for x in changes[1:]
        )
    if name == "D03":
        paused = [r for r in movement if r["phase"] == "paused"]
        stable = [r for r in paused if len(cmd) > 2 and r["step"] <= cmd[2]["step"]][
            -20:
        ]
        result["pause"] = (
            len(stable) == 20
            and all(
                math.dist(r["eef"], stable[0]["eef"]) <= 0.005
                and math.hypot(*r["velocity"]) < 0.005
                for r in stable
            )
            and all(
                r["grip"] < 0 and not any(held(r, o) for o in CARTONS) for r in paused
            )
        )
        result["resume"] = (
            bool(changes) and changes[-1].get("intent", {}).get("tool") == "resume"
        )
    if name in ("D04", "D05"):
        early = next((x["step"] for x in movement if x["phase"] == "lift"), None)
        result["continuous_hold"] = bool(
            early
            and releases
            and len(cmd) > 1
            and early <= cmd[1]["step"] < releases[0]
            and all(
                held(r, grasps[0]) and r["grip"] == 1 for r in rows[early : releases[0]]
            )
        )
        result["return_action"] = changes[-1].get("intent", {}).get("tool") == (
            "return_held" if name == "D04" else "return_then_pick"
        )
        if name == "D05":
            second = next(
                (
                    r["step"]
                    for r in movement
                    if r["target"] == MILK and r["phase"] == "approach"
                ),
                None,
            )
            result["return_before_reach"] = bool(
                second
                and releases
                and releases[0] + 10 < second
                and physical_outcome(rows[:second], JUICE)["at_origin"]
            )
    if name == "D06":
        asks = [x for x in events if x["event"] == "offer"]
        result["offer"] = len(asks) == 1 and set(asks[0]["choices"]) == set(CARTONS)
        wait = (
            rows[asks[0]["step"] + 1 : cmd[2]["step"] + 1]
            if len(cmd) > 2 and asks
            else []
        )
        result["clarification"] = (
            len(wait) >= 10
            and all(r["phase"] == "clarifying" and r["grip"] < 0 for r in wait)
            and all(math.hypot(*r["velocity"]) < 0.005 for r in wait[-10:])
        )
    if name == "D07":
        finals = [x for x in events if x["event"] == "voice_final"]
        result["one_final"] = (
            len(cmd) == 2
            and len(finals) == 1
            and cmd[1]["source"] == "asr"
            and cmd[1]["text"] == finals[0]["text"]
            and cmd[1]["received_ns"] >= finals[0]["at_ns"]
        )
        result["partial_only"] = any(
            x["event"] == "voice_partial" and x["text"] for x in events
        ) and all(x["source"] != "partial" for x in cmd)
    if name == "D08":
        result["receipts"] = [
            x["version"]
            for x in events
            if x["event"] == "receipt" and x["kind"] == "command"
        ] == expect["command_result_order"]
        result["discard"] = any(
            x["event"] == "discard" and x["version"] == 2 and x["kind"] == "command"
            for x in events
        )
        result["no_v2"] = all(x["version"] != 2 for x in rows)
        pred = next(
            (
                x
                for x in events
                if x["event"] == "worker_return"
                and x["kind"] == "command"
                and x["version"] == 2
            ),
            None,
        )
        result["concurrent_request"] = bool(
            pred
            and len(cmd) > 2
            and pred["forward_start_ns"]
            <= cmd[2]["received_ns"]
            < pred["forward_end_ns"]
        )
    if name == "D09":
        starts = [x for x in events if x["event"] == "injection_begin"]
        ends = [x for x in events if x["event"] == "injection_end"]
        result["single_delay"] = (
            len(starts) == len(ends) == 1
            and ends[0]["at_ns"] - starts[0]["at_ns"] >= 10**9
        )
        interval = [
            r
            for r in movement
            if starts
            and ends
            and starts[0]["at_ns"] <= r["begin_ns"]
            and r["end_ns"] <= ends[0]["at_ns"]
        ]
        result["progress_in_delay"] = (
            len(interval) >= 15
            and max(gaps(interval)) <= 100
            and all(r["phase"] == "approach" and r["version"] == 1 for r in interval)
            and xy(rows[interval[0]["step"] - 1], JUICE) - xy(interval[-1], JUICE)
            >= 0.03
        )
    if name == "story":
        result.update(story_checks(rows, events, changes, releases))
    elif name in LONG_TAKES:
        from .bonus import checks as bonus_checks

        result.update(bonus_checks(name, rows, events, changes, releases))
    return result, grasps, approach, releases


def evaluate(folder, *, profile=None):
    p = Path(folder)
    meta = json.loads((p / "metadata.json").read_text())
    rows = records(p / "steps.jsonl")
    e = records(p / "events.jsonl")
    mode, case = meta["mode"], meta["case"]
    if len(rows) <= FIRST:
        raise ValueError("No motion")
    checks = {}
    closed = [x for x in e if x["event"] == "closed"]
    checks["complete"] = (
        len(closed) == 1
        and closed[0]["status"] == "complete"
        and closed[0]["step"] == len(rows) - 1
    )
    checks["one_reset"] = (
        sum(x["event"] == "reset" for x in e) == 1
        and sum(x["phase"] == "reset" for x in rows) == 1
    )
    checks["clock"] = all(
        r["step"] == i
        and abs(r["sim_s"] - i / HZ) < 1e-6
        and r["begin_ns"] <= r["end_ns"]
        and (not i or rows[i - 1]["end_ns"] <= r["begin_ns"])
        for i, r in enumerate(rows)
    )
    checks["no_boundary"] = not any(x["event"] == "boundary" for x in e)
    errors = ownership(rows, e)
    checks["ownership"] = not errors
    outputs = [x for x in e if x["event"] == "worker_return"]
    reviews = [x for x in e if x["event"] == "review"]
    review_count = {}
    for v, same in itertools.groupby(
        sorted(reviews, key=lambda x: x["version"]), key=lambda x: x["version"]
    ):
        frames = {
            rows[x["input_step"]]["rgb_sha256"]
            for x in same
            if math.hypot(*rows[x["input_step"]]["velocity"]) >= 0.005
        }
        review_count[str(v)] = len(frames)
    if mode.startswith("stream"):
        checks["continuous_review"] = max(review_count.values(), default=0) >= 2
    changes = timeline(rows, e)
    objects = {o: physical_outcome(rows, o) for o in CARTONS}
    result, grasps, targets, releases = check_case(
        case, rows, e, changes, objects, mode
    )
    checks.update(result)
    pauses = stalls(rows[FIRST:])
    checks["motion"] = not pauses
    checks["no_placeholder"] = all(
        x["phase"]
        in (
            "approach",
            "descend",
            "grip",
            "lift",
            "carry",
            "lower",
            "release",
            "retreat",
            "clear",
            "paused",
            "clarifying",
        )
        for x in rows[FIRST:]
    )
    checks["handover"] = all(c.get("prior_same_owner", True) for c in changes)
    checks["joined"] = True
    for h in [x for x in e if x["event"] == "handover"]:
        if h["join"]:
            start = rows[h["step"]]
            values = [start["eef"], start["velocity"], start["acceleration"]]
            j = h["join"]
            checks["joined"] &= (
                j["start"] == values
                and max(j["start_errors"] + j["end_errors"]) < 1e-8
                and math.hypot(*j["end"][1]) > 0.0
            )
    active = rows[FIRST:]
    duration = (rows[-1]["end_ns"] - active[0]["begin_ns"]) / 1e9
    outside = [
        r
        for r in active
        if r["phase"] not in ("paused", "clarifying", "grip", "release")
    ]
    voice = None
    if case in ("D07", "story"):
        times = {x["event"]: x for x in e if x["event"].startswith("voice_")}
        if "voice_final" in times and len(changes) > 1:
            end, final = times["voice_end"], times["voice_final"]
            t = changes[-1].get("turn_ns")
            voice = dict(
                audio_ms=end["audio_ms"],
                chunks=end["chunks"],
                text=final["text"],
                playback_ms=(end["at_ns"] - times["voice_start"]["at_ns"]) / 1e6,
                end_to_final_ms=(final["at_ns"] - end["at_ns"]) / 1e6,
                final_to_turn_ms=(t - final["at_ns"]) / 1e6 if t else None,
                end_to_turn_ms=(t - end["at_ns"]) / 1e6 if t else None,
                start_to_turn_ms=(t - times["voice_start"]["at_ns"]) / 1e6
                if t
                else None,
            )
            checks["audio_clock"] = (
                voice["audio_ms"] <= voice["playback_ms"] < voice["audio_ms"] + 500
            )
        else:
            checks["audio_clock"] = False
    files = json.loads((p / "replicas.json").read_text())
    first = [w["warmup"][0]["inference_ms"] for w in files["workers"]]
    count = len(files["workers"])
    checks["hardware"] = (
        count == (4 if mode == "stream-4" else 1)
        and len({x["device"] for x in files["workers"]}) == count
        and all(
            "4090" in w["hardware"]
            and w["dtype"] == "torch.bfloat16"
            and w["model"] == (profile.name if profile else "Fast-RUA-4B-SFT")
            for w in files["workers"]
        )
    )
    if profile:
        checks["experiment"] = meta.get(
            "experimental_model"
        ) == profile.name and profile.valid_pool(files)
    elif "experimental_model" in meta:
        checks["hardware"] = False
    return dict(
        run=p.name,
        case=case,
        mode=mode,
        trial=meta.get("trial"),
        case_pass=all(checks.values()),
        untriggered=bool(meta["stimuli"] and len(changes) < meta["stimuli"]),
        checks=checks,
        failures=[k for k, v in checks.items() if not v],
        final_libero_success=rows[-1]["libero_success"],
        steps=len(rows) - 1,
        sim_seconds=rows[-1]["sim_s"],
        motion_wall_s=duration,
        cameras_hz=len(active) / duration,
        control_hz=(len(active) - 1)
        * 1e9
        / (active[-1]["begin_ns"] - active[0]["begin_ns"]),
        model_hz=sum(x["forward_start_ns"] >= active[0]["begin_ns"] for x in outputs)
        / duration,
        all_control_gaps_ms=stats(gaps(active)),
        distinct_review_frames=review_count,
        review_hz=sum(review_count.values()) / duration,
        review_conflicts=sum(x["conflict"] for x in reviews),
        inferences=len(outputs),
        cold=files["cold"],
        boot_ms=next((x["boot_ms"] for x in e if x["event"] == "ready"), None),
        cold_forward_ms=first,
        warm_forward_ms=[w["warmup"][1]["inference_ms"] for w in files["workers"]],
        peak_mib=max(
            (x["peak_mib"] for w in files["workers"] for x in w["warmup"]), default=None
        ),
        targets=targets,
        grasps=grasps,
        releases=releases,
        objects=objects,
        stalls=pauses,
        movement=trajectory(outside),
        version_errors=errors,
        changes=changes,
        voice=voice,
    )


def print_summary(s):
    print(
        s["run"],
        "OK" if s["case_pass"] else s["failures"],
        "native",
        s["final_libero_success"],
        "stalls",
        s["stalls"],
        "turn ms",
        [round(x["turn_ms"], 1) for x in s["changes"] if x["turn_ms"]],
    )
