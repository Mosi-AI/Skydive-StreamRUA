"""Read-only scoring. No recognition, actuator, cue or simulator side effects."""

from __future__ import annotations

import json
from bisect import bisect_right
from pathlib import Path

import numpy as np

from .feedback import ARMS, SUBSTEPS, read_samples, rows, sample_times, schema
from .geometry import EPS, Flight, contact_columns
from .layout import SEED, TRAYS
from .provenance import check_cue, check_drives, check_links, tool


def _durable_turn(x, hand, begin, end):
    """First physical reversal of at least 1 mm, sustained for 40 ms."""
    moved = (x < x[begin - 1] - 0.001) & (hand < hand[begin - 1] - 0.001)
    for i in np.flatnonzero(moved[begin : end + 1]) + begin:
        if i + 9 <= end and moved[i : i + 10].all():
            return int(i)
    return None


def _edit(flight, controls, events, times, mode):
    finals = [e for e in events if e["event"] == "final"]
    edits = [e for e in events if e["event"] == "speech" and e["version"] == 2]
    cuts = [e for e in events if e["event"] == "interrupt" and e["version"] == 2]
    result = {
        "asr": [e["text"] for e in finals],
        "interrupted": len(cuts) == 1 and cuts[0]["prior"] == 1,
    }
    if [e["version"] for e in finals] != [1, 2] or len(edits) != 1:
        return False, result
    onset = finals[1]["onset_ns"]
    final = finals[1]["final_ns"]
    start = edits[0]["start_ns"]
    if not times[0] <= start <= onset <= final <= times[-1]:
        return False, result
    speech, audible, ready = [bisect_right(times, t) - 1 for t in (start, onset, final)]
    result.update(
        start_sample=speech,
        trigger_step=bisect_right([row["end"] for row in controls], start) - 1,
        audible_sample=audible,
        asr_sample=ready,
        receiver_supported_at_onset=None,
    )
    if not flight.shared or not flight.window or flight.receiver is None:
        return False, result
    hand = flight.receiver
    first = next(
        (
            row
            for row in controls
            if row["owner"] == 2
            and not row["hold"]
            and not row["state"]["action"][ARMS[hand]]["hold"]
        ),
        None,
    )
    if not first:
        return False, result
    takeover = (first["step"] - 1) * SUBSTEPS + 1
    result.update(
        receiver_first_drive_sample=takeover,
        receiver_after_final_ms=(times[takeover] - final) / 1e6,
        receiver_after_onset_ms=(times[takeover] - onset) / 1e6,
    )
    last = flight.window[1]
    if not flight.shared[1] < speech <= audible <= ready < takeover < last:
        return False, result
    solo = flight.solo[:, hand]
    begin = int(np.flatnonzero(~solo[: speech + 1])[-1]) + 1
    if begin >= speech:
        return False, result
    tcp = tool(flight.samples)[0][:, hand, 0]
    bar = flight.xyz
    # The receiving hand must already have changed the bar's position, in
    # the original direction, after the other hand relinquished contact.
    old_center = TRAYS["left"][0]
    progress = np.linalg.norm(bar[begin, :2] - old_center) - np.linalg.norm(
        bar[speech, :2] - old_center
    )
    old_dx = bar[speech, 0] - bar[begin, 0]
    hand_dx = tcp[speech] - tcp[begin]
    new_dx = bar[last, 0] - bar[takeover - 1, 0]
    new_hand_dx = tcp[last] - tcp[takeover - 1]
    before = max(begin, speech - SUBSTEPS)
    moving = bar[speech, 0] - bar[before, 0] > 0.0004
    turn = _durable_turn(bar[:, 0], tcp, takeover, last)
    supported = bool(solo[speech : takeover + 1].all())
    current = controls[result["trigger_step"]]
    live = not current["hold"] and current["owner"] == 1 and not current["done"]
    result.update(
        receiver_supported_at_onset=bool(solo[audible]),
        receiver_exclusive_through_speech_and_takeover=supported,
        active_during_edit=live,
        blue_distance_decrease_mm=float(progress * 1000),
        original_bar_dx_mm=float(old_dx * 1000),
        original_arm_dx_mm=float(hand_dx * 1000),
        changed_bar_dx_mm=float(new_dx * 1000),
        changed_arm_dx_mm=float(new_hand_dx * 1000),
        turn_sample=turn,
        turn_after_final_ms=None if turn is None else (times[turn] - final) / 1e6,
        turn_after_onset_ms=None if turn is None else (times[turn] - onset) / 1e6,
    )
    ok = (
        live
        and moving
        and supported
        and turn is not None
        and old_dx >= 0.015
        and hand_dx >= 0.015
        and progress > 0.005
        and new_dx <= -0.020
        and new_hand_dx <= -0.020
        and (mode == "serial" or result["interrupted"])
    )
    return bool(ok), result


def _assess(run_dir: Path):
    meta = json.loads((run_dir / "meta.json").read_text())
    if not (
        meta["scene"] == "twin"
        and meta["info"]["seed"] == SEED
        and meta["info"]["joint_feedback"] == schema()
        and meta["mode"] in ("stream", "serial")
    ):
        raise ValueError("Unexpected apparatus")
    controls = rows(run_dir / "states.jsonl")
    events = rows(run_dir / "events.jsonl")
    times = sample_times(run_dir, controls)
    samples = read_samples(run_dir, controls)
    checks = check_links(samples) | check_drives(run_dir, controls, events, samples)
    cue = check_cue(controls, samples)
    checks["encoder_trigger_step"] = cue
    flight = Flight(samples, contact_columns(controls, samples))
    passed, support = flight.support()
    redirected, speech = _edit(flight, controls, events, times, meta["mode"])
    placed, release = flight.landing()
    impacts = samples["impact"][:, 1:]
    conditions = {
        "continuous_midair_pass": passed,
        "encoder_trigger_verified": cue is not None
        and speech.get("trigger_step") == cue,
        "live_destination_change": redirected,
        "stable_orange_release": placed,
        "no_inter_arm_or_self_collision": not bool((impacts[:, :2] > EPS).any()),
        "completed": any(e["event"] == "settled" and e["version"] == 2 for e in events),
    }
    intervals = np.diff(times[1:]) / 1e6
    historical = dict(
        conditions,
        continuous_midair_pass=support.get("original_normal_only_pass", False),
    )
    return {
        "success": all(conditions.values()),
        "original_normal_only_success": all(historical.values()),
        "support_method": (
            "Corrected COM momentum estimate during exclusive two-pad contact. "
            "PhysX contact reports omit tangential impulses. The historical result "
            "used the signed vertical projection of normal impulses alone."
        ),
        "criteria": conditions,
        "scope": "Custom RoboTwin 2.0 physical handoff. One fixed scene.",
        "control_steps": len(controls) - 1,
        "physics_steps": len(samples) - 1,
        "solver_spacing_ms_p50_p95_max": np.percentile(
            intervals, [50, 95, 100]
        ).tolist()
        if len(intervals)
        else None,
        "impact_samples": dict(
            zip(
                ("inter_arm", "self", "fixtures"),
                (impacts > EPS).sum(axis=0).tolist(),
                strict=True,
            )
        ),
        "handoff": support,
        "edit": speech,
        "landing": release,
        "audit": checks,
    }


def evaluate(run_dir: Path) -> dict:
    """Partial or inconsistent evidence never yields a passing score."""
    try:
        return _assess(Path(run_dir))
    except (ValueError, KeyError, TypeError, OSError, IndexError) as exc:
        return {"success": False, "evidence_error": str(exc)}
