"""Post-hoc scores. Never imported during control or in the policy process."""

from __future__ import annotations

import csv
import itertools
import json
import math
from pathlib import Path

MILK, JUICE, BASKET = "milk_1", "orange_juice_1", "basket_1"


def rows(root, file):
    with (root / file).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def read(file):
    return json.loads(file.read_text(encoding="utf-8"))


def longest(flags):
    return max(
        (len(list(group)) for key, group in itertools.groupby(flags) if key), default=0
    )


def physical(trace, target):
    initial = trace[0]["objects"]
    z0 = initial[target]["pos"][2]
    lifted = []
    settled = []
    for row in trace:
        item = row["objects"][target]
        flags = item["contacts"]
        held = flags["left_pad"] and flags["right_pad"]
        lifted.append(held and item["pos"][2] - z0 > 0.08 and not flags["on_table"])
        settled.append(
            not flags["any_gripper"]
            and flags["on_basket"]
            and flags["in_basket"]
            and not flags["on_table"]
            and row["opening_mm"] >= 70
            and row["eef"][2] >= 0.2
        )
    drift = {
        n: round(
            1000 * max(math.dist(r["objects"][n]["pos"], obj["pos"]) for r in trace), 3
        )
        for n, obj in initial.items()
        if n not in (target, BASKET)
    }
    stable = sum(1 for _ in itertools.takewhile(bool, reversed(settled)))
    duration = longest(lifted)
    terminal_drift_mm = None
    if stable >= 10:
        final = trace[-1]["objects"][target]["pos"]
        terminal_drift_mm = round(
            1000
            * max(math.dist(r["objects"][target]["pos"], final) for r in trace[-10:]),
            3,
        )
    passed = (
        duration >= 5
        and stable >= 10
        and terminal_drift_mm < 5
        and max(drift.values(), default=0) <= 15
    )
    return {
        "target": target,
        "physical_pass": passed,
        "peak_lift_mm": round(
            1000 * max(r["objects"][target]["pos"][2] - z0 for r in trace), 3
        ),
        "consecutive_grasp_lift_steps": duration,
        "released_and_settled_steps": stable,
        "last_half_second_max_mm": terminal_drift_mm,
        "unrelated_max_mm": drift,
    }


def ms(start, end):
    return None if end is None else round((end - start) * 1e-6, 3)


def packet_clocks(utterance, control):
    """Keep initial silence, transport arrival and VAD distinct on the same host clock."""
    first_packet = next(
        (p["at"] for p in utterance.get("chunks", []) if p["samples"] > 0), None
    )
    first_audible = utterance.get("onset_ns")
    return {
        "first_packet_to_control_ms": ms(first_packet, control)
        if first_packet is not None
        else None,
        "onset_to_control_ms": ms(first_audible, control)
        if first_audible is not None
        else None,
    }


def direction(trace, target, other, owner):
    """First two consecutive samples gaining on the requested side in table XY.

    This is a directional measurement. To call it a reversal also require an
    earlier command with a measured response in the opposite direction.
    """
    a = trace[0]["objects"][target]["pos"]
    b = trace[0]["objects"][other]["pos"]
    axis = [x - y for x, y in zip(a[:2], b[:2])]
    size = math.hypot(*axis)
    previous = False
    for before, row in itertools.pairwise(trace):
        delta = [x - y for x, y in zip(row["eef"], before["eef"])]
        aligned = (
            row["owner"] == owner
            and sum(d * v for d, v in zip(delta, axis)) > 0.0001 * size
        )
        if previous and aligned:
            return row["end"]
        previous = aligned
    return None


def advance_mm(trace, target, other, owner):
    """Signed horizontal progress in the first 50 mm of actual travel."""
    destinations = trace[0]["objects"]
    axis = [
        x - y
        for x, y in zip(destinations[target]["pos"][:2], destinations[other]["pos"][:2])
    ]
    size = math.hypot(*axis)
    remaining = 0.050
    projected = 0
    for before, row in itertools.pairwise(trace):
        if row["owner"] != owner:
            continue
        distance = math.dist(row["eef"], before["eef"])
        fraction = min(1.0, remaining / distance) if distance else 0.0
        projected += (
            fraction
            * sum((x - y) * v for x, y, v in zip(row["eef"], before["eef"], axis))
            / size
        )
        remaining -= distance
        if remaining <= 0:
            break
    return round(projected * 1000, 3)


def command_distances(trace, events, targets):
    """Only measured goto requests which actually drove a step count as aims.

    This prevents an approach to a distractor in the correct half of the table
    from being called a correct intermediate aim.
    """
    executing = {row["index"] for row in trace[1:]}
    retained = {}
    call = None
    for event in events:
        if event["kind"] == "motion" and event["name"] == "goto":
            call = event
        if call is not None and event["kind"] == "goto" and not event["dry_run"]:
            owner = call["owner"]
            if call["index"] in executing and 0 < owner <= len(targets):
                origin = trace[0]["objects"][targets[owner - 1]]["pos"][:2]
                offset = round(math.dist(origin, event["target"][:2]) * 1000, 3)
                retained[owner] = min(retained.get(owner, math.inf), offset)
        if event["kind"] == "tool_end":
            call = None
    return retained


def cancellation(events, previous, begin, onset_ns):
    """Never count late notifications, raced completions or obsolete results as aborted work."""
    attempt = next(
        (e for e in events if e["kind"] == "cancel" and e["previous"] == previous), None
    )
    result = next(
        (
            e
            for e in events
            if attempt and e["kind"] == "reply" and e["seq"] == attempt["seq"]
        ),
        None,
    )
    requested = attempt.get("requested_ns", attempt["ns"]) if attempt else None
    sent = attempt.get("sent_ns") if attempt else None
    seen = result.get("cancel_seen_ns") if result else None
    done = result["emitted"] if result else None
    driver = result.get("received_ns", result["ns"]) if result else None
    if not attempt:
        state = "none"
    elif not result:
        state = "pending"
    elif (
        done < requested
        or done > driver
        or (seen is not None and not requested <= seen <= done)
    ):
        # Legacy code recorded the instant *after* sendall. A fast worker can
        # finish before that host timestamp. Its true abort latency is unknown.
        state = "race"
    elif result["cancelled"] and result["stale"]:
        state = "confirmed"
    else:
        state = "completed"
    valid = state == "confirmed"
    return {
        "cancel_state": state,
        "cancel_request_ns": requested,
        "cancel_sent_ns": sent,
        "cancel_seen_ns": seen,
        "cancel_done_ns": done,
        "cancel_driver_ns": driver,
        "speech_to_cancel_ms": ms(begin, requested),
        "onset_to_cancel_ms": ms(onset_ns, requested) if onset_ns else None,
        "cancel_to_seen_ms": ms(requested, seen) if valid else None,
        "cancel_to_ack_ms": ms(requested, done) if valid else None,
        "cancel_to_driver_ms": ms(requested, driver) if valid else None,
    }


def first_token_for(events, dispatch):
    # Version reflects the current reactor state. An older worker may deliver
    # a queued token in this same interval, so bind TTFT to the query ID.
    return next(
        (
            event
            for event in events
            if dispatch
            and event["kind"] == "first_token"
            and event["seq"] == dispatch["seq"]
        ),
        None,
    )


def interaction(trace, events, spoken, targets):
    timings = []
    aims = command_distances(trace, events, targets)
    valid = len(spoken) == len(targets) == sum(e["kind"] == "request" for e in events)
    for ver, (utterance, target) in enumerate(zip(spoken, targets), 1):

        def first(kind, ver=ver):
            return next(
                (e for e in events if e["kind"] == kind and e["version"] == ver), None
            )

        request = first("request")
        end = utterance["final"]
        if not request or (request["asr_final"], request["text"]) != (
            end,
            utterance["text"],
        ):
            valid = False
            continue
        begin = utterance["start"]
        motion, dispatched = first("motion"), first("dispatch")
        tok = first_token_for(events, dispatched)
        onset = next((r["begin"] for r in trace if r["owner"] == ver), None)
        other = MILK if target == JUICE else JUICE
        response = direction(trace, target, other, ver)
        progress = advance_mm(trace, target, other, ver)
        moving = [
            r["begin"]
            for r in trace[1:]
            if r["owner"] == ver - 1
            and begin <= r["begin"] <= end
            and math.dist(trace[r["step"] - 1]["eef"], r["eef"]) > 0.0001
        ]
        active = bool(moving)
        complete = None
        if motion:
            initial = next(
                (
                    e["cell"]
                    for e in events
                    if e["kind"] == "tool_start" and e["seq"] == motion["seq"]
                ),
                None,
            )
            complete = next(
                (
                    e["emitted"]
                    for e in events
                    if e["kind"] in ("prefix", "reply")
                    and e["seq"] == motion["seq"]
                    and (initial == motion["cell"] or e["kind"] == "reply")
                    and e["emitted"] <= motion["ns"]
                ),
                None,
            )
        onset_ns = utterance.get("onset_ns")
        timings.append(
            {
                "version": ver,
                "speech_ms": ms(begin, end),
                "accepted_ms": ms(end, request["received"]),
                "ttft_ms": ms(dispatched["dispatch"], tok["emitted"])
                if tok and dispatched
                else None,
                "final_to_token_ms": ms(end, tok["emitted"]) if tok else None,
                "final_to_motion_call_ms": ms(end, motion["ns"]) if motion else None,
                "final_to_control_ms": ms(end, onset),
                "speech_to_control_ms": ms(begin, onset),
                **packet_clocks(utterance, onset),
                "final_to_direction_ms": ms(end, response),
                "speech_to_direction_ms": ms(begin, response),
                "speech_while_moving": active,
                "audible_speech_while_moving": any(t >= onset_ns for t in moving)
                if onset_ns
                else None,
                "first_50mm_projection_mm": progress,
                "onset_ms": ms(begin, onset_ns),
                "closest_command_mm": aims.get(ver),
                **cancellation(events, ver - 1, begin, onset_ns),
                "final_to_motion_output_ms": ms(end, complete),
            }
        )
        valid &= bool(onset and response and progress >= 10.0 and (ver == 1 or active))
    return (
        bool(valid),
        all(aims.get(i, math.inf) <= 60 for i in range(1, len(targets) + 1)),
        timings,
    )


def hardware(root):
    file = root / "gpu.csv"
    if not file.is_file():
        return {}
    cards = {}
    with file.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            card = cards.setdefault(
                row["index"], {"peak_mib": 0, "samples": 0, "util_sum": 0.0}
            )
            card["samples"] += 1
            card["peak_mib"] = max(card["peak_mib"], int(row["used_mib"]))
            card["util_sum"] += float(row["util_pct"])
    for card in cards.values():
        card["mean_util_pct"] = round(card.pop("util_sum") / card["samples"], 2)
    return cards


def continuity(trace):
    speed, velocities, gaps = [], [], []
    for a, b in itertools.pairwise(trace):
        velocities.append([(y - x) * 20 for x, y in zip(a["eef"], b["eef"])])
        speed.append(math.hypot(*velocities[-1]))
        gaps.append(ms(a["begin"], b["begin"]))
    accelerations = [math.dist(a, b) * 20 for a, b in itertools.pairwise(velocities)]
    return {
        "tcp_peak_m_s": round(max(speed, default=0), 5),
        "tcp_peak_m_s2": round(max(accelerations, default=0), 5),
        "max_host_gap_ms": max(gaps, default=0),
    }


def analyze(root):
    root = Path(root)
    reverse = read(root / "config.json")["reverse"]
    target, other = (MILK, JUICE) if reverse else (JUICE, MILK)
    trace, events = rows(root, "steps.jsonl"), rows(root, "events.jsonl")
    spoken = read(root / "speech.json")["utterances"]
    result = physical(trace, target)
    steering, aim, timing = interaction(trace, events, spoken, [target, other, target])
    obsolete = sum(e["kind"] == "motion" and e["version"] != e["owner"] for e in events)
    cancelled = sum(t["cancel_state"] == "confirmed" for t in timing)
    races = sum(t["cancel_state"] == "race" for t in timing)
    interrupted = sum(e["kind"] == "yield" for e in events)
    done = any(e["kind"] == "end" for e in events)
    windows = []
    tokens = peak = 0
    for file in sorted(root.glob("q*/reply.json")):
        reply = read(file)
        report = reply["report"]
        windows.append((report["started_ns"], report["done_ns"]))
        tokens += len(reply["ids"])
        peak = max(peak, report.get("peak_bytes") or 0)
    elapsed = sum(end - start for start, end in windows)
    overlap = sum(
        max(0, min(r["begin"] + 50_000_000, end) - max(r["begin"], start))
        for r in trace[1:]
        for start, end in windows
    )
    superseded = sum(e["kind"] == "supersede" for e in events)
    retired = sum(
        1
        for row in trace[1:]
        if row["owner"] < len(spoken) and row["begin"] >= spoken[row["owner"]]["final"]
    )
    return {
        "score_version": 4,
        "cancel_races": races,
        "gpu": hardware(root),
        "continuity": continuity(trace),
        "prior_owner_steps_after_asr": retired,
        **result,
        "steering_pass": steering,
        "aim_pass": aim,
        "timings": timing,
        "steps": len(trace) - 1,
        "stale_new_calls": obsolete,
        "cancelled_inference": cancelled,
        "interrupted_moves": interrupted,
        "superseded_jobs": superseded,
        "complete": done,
        "tokens": tokens,
        "policy_peak_bytes": peak or None,
        "policy_tokens_s": round(tokens * 1e9 / elapsed, 3) if elapsed else None,
        "inference_over_control": round(
            overlap / (50_000_000 * max(1, len(trace) - 1)), 5
        ),
        "passed": bool(
            result["physical_pass"]
            and steering
            and aim
            and not obsolete
            and done
            and superseded == 2
            and cancelled
            and interrupted
        ),
    }
