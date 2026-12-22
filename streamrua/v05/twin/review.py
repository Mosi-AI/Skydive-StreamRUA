"""Offline physical and optical audit for the two tabletop transfers."""

from __future__ import annotations

import json
import math
from bisect import bisect_right

import numpy as np
from scipy.spatial.transform import Rotation

from ...actions.robotwin import _PAD_M
from ...shared.robotwin import evaluate as original_score
from ...shared.robotwin.transition import reference
from .d435 import verify
from .feedback import ARMS, SUBSTEPS, rows, sample_times
from .profile import path
from .provenance import check_links, forward, tool
from .samples import read, schema
from .showcase import HZ, SEEDS, Cue, Reading, parts, read_action


def _require(ok, why):
    if not ok:
        raise ValueError(why)


def requests(controls, events, team):
    """Use timestamps, even when a complete control interval delayed ASR polling."""
    speech = [e for e in events if e["event"] == "speech"]
    finals = [e for e in events if e["event"] == "final"]
    expected = [1, 2, 3] if team else [1, 2]
    ends = [r["end"] for r in controls]
    _require(
        all(
            [row["version"] for row in series] == expected
            for series in (speech, finals)
        ),
        "Missing or duplicate recognized speech",
    )
    out = []
    last = ends[0]
    for event, final in zip(speech, finals, strict=True):
        start = event["start_ns"]
        onset = final["onset_ns"]
        stamp = final["final_ns"]
        _require(
            last <= start <= onset <= stamp <= ends[-1] and final["text"].strip(),
            "Invalid speech interval",
        )
        out.append(
            {
                "kind": "request",
                "version": event["version"],
                "speech_start": start,
                "onset_ns": onset,
                "received": stamp,
                "step": bisect_right(ends, stamp) - 1,
            }
        )
        last = stamp
    return out


def cue_step(controls, team):
    cue = Cue(team)
    for row in controls:
        if row["version"] != 1:
            continue
        state = row["state"]
        readings = []
        for prefix in ("", "right_") if team else ("",):
            x, _, z = state[prefix + "eef"]
            readings.append(
                Reading(
                    1000 * x,
                    1000 * z,
                    state[prefix + "opening_mm"],
                    20 * float(np.float32(0.04)) * state[prefix + "drive_percent"],
                )
            )
        if cue.due(readings, 1, 0, not row["done"] and row["owner"] == 1):
            return row["step"]
    return None


def _registers(drive, hand, command, first, before, tick, part):
    """Check every applied joint and finger setpoint, including held axes."""
    start = np.asarray(drive["q_start"])
    end = np.asarray(drive["q_target"])
    _require(drive["hold"] is (command is None), "Uncommanded arm")
    previous = before["q" if first and command else "drive"][hand, :7]
    _require(np.array_equal(start.astype("f"), previous), "Wrong joint origin")
    if not command:
        _require(np.array_equal(end, start), "Changed hold reference")
    positions = np.linspace(start, end, SUBSTEPS + 1)[1:]
    _require(
        np.array_equal(positions.astype("f"), part["drive"][:, hand, :7]),
        "Joint reference mismatch",
    )
    velocity = (end - start) * HZ
    _require(
        np.allclose(velocity, drive["qd_target"], rtol=0, atol=1e-11),
        "Changed nominal velocity",
    )
    if "qd_initial" in drive:
        measured = before["qd"][hand, :7]
        _require(
            first and command and np.array_equal(measured, drive["qd_initial"]),
            "Inconsistent transition velocity",
        )
        velocity = np.asarray(
            [reference(drive["qd_initial"], velocity, i) for i in range(SUBSTEPS)]
        )
    _require(
        np.all(velocity.astype("f") == part["drive_velocity"][:, hand, :7]),
        "Joint velocity mismatch",
    )
    desired = tick * float(np.float32(0.04)) / 100
    ramp = -0.01 + np.array(drive["gripper_ramp"]) * 0.06
    _require(
        np.allclose(ramp, desired, rtol=0, atol=1e-12)
        and np.all(part["drive"][:, hand, 7:] == ramp.astype("f")[:, None]),
        "Applied jaw reference differs from requested pressure",
    )


def drives(controls, samples, key):
    physical = samples[::SUBSTEPS]
    tcp, rot = tool(physical)
    pos, orientation = list(forward(physical["drive"].astype(float)))[8]
    target = pos + _PAD_M * orientation[..., 2] - [0, 0, 0.74]
    for i, prefix in enumerate(("", "right_")):
        logged = np.array([row["state"][prefix + "eef"] for row in controls])
        _require(
            np.allclose(logged, tcp[:, i], atol=2e-6, rtol=0), "Logged TCP mismatch"
        )
        gap = np.array([row["state"][prefix + "opening_mm"] for row in controls])
        measured = physical["q"][:, i, 7:].sum(axis=1).astype(float) * 1000
        _require(np.array_equal(gap, measured), "Measured finger gap mismatch")
        if key == "team" or i == 0:
            velocity = np.diff(samples["drive"][:, i, 7:], axis=0) * 0.05
            _require(
                np.array_equal(velocity, samples["drive_velocity"][1:, i, 7:]),
                "Changed jaw velocity registers",
            )
    source = None
    used = set()
    peak_m = peak_rad = 0.0
    joins = 0
    for i, row in enumerate(controls[1:], 1):
        state = row["state"]
        active = not row["hold"]
        identity = (row["seq"], row["index"]) if active else None
        first = active and identity != source
        if first:
            _require(identity not in used, "Repeated motion")
            used.add(identity)
            line = row["line"]
            move = read_action(line.removeprefix("GUARD "), key)
            origin = i - 1
            phase = 0.0
        if active:
            finished = i - origin == move.ticks
            _require(
                i - origin <= move.ticks
                and row["done"] == finished
                and row["line"] == line
                and phase < state["phase"] <= 1
                and finished == (state["phase"] == 1),
                "Changed duration, motion line or interpolation direction",
            )
            phase = state["phase"]
        source = identity
        start = (i - 1) * SUBSTEPS
        part = samples[start + 1 : start + SUBSTEPS + 1]
        for hand, side in enumerate(ARMS):
            command = parts(move)[hand] if active else None
            drive = state["action"][side]
            if hand == 1 and key == "redirect":
                _require(
                    drive is None
                    and np.all(part["drive"][:, 1] == samples[0]["drive"][1]),
                    "Parked arm was commanded",
                )
                continue
            field = ("right_" if hand else "") + "drive_percent"
            before = controls[i - 1]["state"][field]
            if command:
                initial = controls[origin]["state"][field]
                expected = initial + (command.grip - initial) * phase
                xyz, attitude = path(
                    command, tcp[origin, hand], rot[origin, hand], phase
                )
                peak_m = max(peak_m, float(np.linalg.norm(xyz - target[i, hand])))
                actual = Rotation.from_matrix(orientation[i, hand])
                peak_rad = max(peak_rad, float((actual.inv() * attitude).magnitude()))
            else:
                expected = before
            _require(
                math.isclose(expected, state[field], abs_tol=1e-8, rel_tol=0),
                "Changed jaw target",
            )
            ramp = np.linspace(before, state[field], SUBSTEPS + 1)[1:]
            _registers(drive, hand, command, first, samples[start], ramp, part)
            joins += int("qd_initial" in drive)
    _require(peak_m < 5e-5 and peak_rad < 2e-4, "IK target off model path")
    return {
        "commands": len(used),
        "balanced_transitions": joins,
        "max_ik_error_mm": peak_m * 1000,
        "max_ik_error_rad": peak_rad,
    }


def turn(samples, times, report, request):
    """First >=1 mm physical reversal sustained 40 ms by both carrier and block."""
    arm = report.get("carrier", "left")
    hand = ARMS.index(arm)
    first = (report["takeover_step"] - 1) * SUBSTEPS + 1
    last = report["transfer_step_interval"][1] * SUBSTEPS
    onset = bisect_right(times, request["onset_ns"]) - 1
    sign = 1 if report["destination"] == "left" else -1
    x = samples["body"][:, 0, 0].astype(float)
    wrist = tool(samples)[0][:, hand, 0]
    moved = (sign * (x - x[first - 1]) >= 0.001) & (
        sign * (wrist - wrist[first - 1]) >= 0.001
    )
    change = next(
        (
            int(i)
            for i in np.flatnonzero(moved[first : last + 1]) + first
            if i + 9 <= last and moved[i : i + 10].all()
        ),
        None,
    )
    return {
        "carrier": arm,
        "onset_sample": onset,
        "takeover_sample": first,
        "turn_sample": change,
        "onset_to_first_solver_ms": (times[first] - request["onset_ns"]) / 1e6,
        "onset_to_durable_turn_ms": (times[change] - request["onset_ns"]) / 1e6
        if change
        else None,
        "block_lift_at_onset_mm": float(
            samples["body"][onset, 0, 2] - samples["body"][0, 0, 2]
        )
        * 1000,
    }


def evaluate(root):
    info = json.loads((root / "meta.json").read_text())["info"]
    key = info["task_id"]
    team = key == "team"
    _require(
        key in SEEDS
        and info["seed"] == SEEDS[key]
        and info["joint_feedback"] == schema(),
        "Unexpected physical layout",
    )
    controls = rows(root / "states.jsonl")
    events = rows(root / "events.jsonl")
    times = sample_times(root, controls)
    samples = read(root, controls, times)
    audit = check_links(samples) | drives(controls, samples, key)
    optics = verify(root, info, controls)
    edits = requests(controls, events, team)
    result = original_score(controls, edits, reverse=team, dual_arm=team, team=team)
    cue = cue_step(controls, team)
    checks = dict(result.get("checks", {}))
    checks.update(
        original_physics=bool(result["passed"]),
        encoder_cue=cue is not None and result.get("speech_step") == cue,
        finalized=any(
            e["event"] == "settled" and e["version"] == len(edits) for e in events
        ),
    )
    measured = {}
    if "transfer_step_interval" in result:
        measured = turn(samples, times, result, edits[1])
    checks["physical_turn"] = measured.get("turn_sample") is not None
    return {
        "success": all(checks.values()),
        "checks": checks,
        "original_score": result,
        "cue_step": cue,
        "measured": measured,
        "audit": audit,
        "optics": optics,
        "physics_steps": len(samples) - 1,
        "control_steps": len(controls) - 1,
    }
