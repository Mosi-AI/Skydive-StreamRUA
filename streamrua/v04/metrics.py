"""Host-clock timing. Geometry is used offline, never sent into control."""

from __future__ import annotations

import csv
import itertools
import math
import statistics
from collections import defaultdict

from .audit import read, rows


def ms(origin, end):
    if origin is not None and end is not None:
        return round((end - origin) / 1e6, 3)
    return None


def union(windows):
    result = []
    for begin, end in sorted(windows):
        if end < begin:
            raise ValueError("Reversed interval")
        if result and result[-1][1] >= begin:
            result[-1][1] = max(end, result[-1][1])
        else:
            result.append([begin, end])
    return result


def overlap(left, right):
    """Intersection and both denominators. Never double-count concurrent jobs."""
    a, b = union(left), union(right)
    joint = sum(max(0, min(y, t) - max(x, s)) for x, y in a for s, t in b)
    durations = [sum(y - x for x, y in intervals) for intervals in (a, b)]
    return {
        "joint_ms": ms(0, joint),
        "inference_ms": ms(0, durations[0]),
        "motion_tick_ms": ms(0, durations[1]),
        "fraction_of_inference": round(joint / durations[0], 5)
        if durations[0]
        else None,
        "fraction_of_motion_ticks": round(joint / durations[1], 5)
        if durations[1]
        else None,
    }


def gpu_samples(root, begin, end):
    path = root / "gpu.csv"
    if not path.is_file() and root.parent.name.split("-")[2:3] == ["series"]:
        path = root.parent / "gpu.csv"
    if not path.is_file():
        return []
    devices = defaultdict(list)
    with path.open() as source:
        for row in csv.DictReader(source):
            if begin <= int(row["monotonic_ns"]) <= end:
                devices[row["index"]].append(row)
    return [
        {
            "index": int(k),
            "samples": len(v),
            "peak_mib": max(float(d["used_mib"]) for d in v),
            "mean_util_pct": round(statistics.mean(float(d["util_pct"]) for d in v), 2),
        }
        for k, v in sorted(devices.items())
    ]


def physical_direction(scene, version, steps, score):
    """Task-specific motion confirmation. Leave an undefined reversal blank."""
    if scene == "robotwin":
        t = score.get("turn_step") if version == 2 else None
        return steps[t]["end"] if t else None
    if scene == "libero":
        from .libero.audit import JUICE, MILK, direction

        target = score.get("target")
        if not target:
            return None
        other = JUICE if target == MILK else MILK
        if version == 2:
            target, other = other, target
        return direction(steps, target, other, version)
    # The undo may start after a completed lift. Observe genuine downward
    # motion without calling a new pickup a change of direction.
    if scene == "dojo" and version == 2:
        previous = False
        for x, y in itertools.pairwise(steps):
            moved = (
                y["owner"] == version
                and y["state"]["eef"][2] < x["state"]["eef"][2] - 0.0001
            )
            if moved and previous:
                return y["end"]
            previous = moved
    return None


def motion_stats(scene, steps, *, right=False):
    states = [s.get("state", s) for s in steps]
    if right and scene != "robotwin":
        raise ValueError("Right-hand metrics require RoboTwin")
    eef, qpos = ("right_eef", "right_qpos") if right else ("eef", "qpos")
    arm = slice(8, 14) if scene == "dojo" else slice(0, 7)
    timing = "sim_time" if scene == "libero" else "time_s"
    v, joints, spacing = [], [], []
    for i, (a, b) in enumerate(itertools.pairwise(states), 1):
        dt = b[timing] - a[timing]
        if dt <= 0:
            raise ValueError("Non-increasing physics time")
        v.append([(y - x) / dt for x, y in zip(a[eef], b[eef], strict=True)])
        joints.append(
            max(abs(y - x) for x, y in zip(a[qpos][arm], b[qpos][arm], strict=True))
        )
        if i > 1:
            spacing.append(ms(steps[i - 1]["begin"], steps[i]["begin"]))
    return {
        "sim_s": round(states[-1][timing] - states[0][timing], 6),
        "max_arm_step_rad": round(max(joints, default=0), 7),
        "max_speed_m_s": round(max((math.hypot(*d) for d in v), default=0), 6),
        "max_velocity_change_m_s": round(
            max((math.dist(x, y) for x, y in itertools.pairwise(v)), default=0), 6
        ),
        "longest_tick_interval_ms": max(spacing, default=None),
    }


def queries(root, events, native):
    runs = {}
    for e in events:
        if e["kind"] == "dispatch":
            seq = e["seq"]
            runs[seq] = {
                "seq": seq,
                "version": e["version"],
                "phase": e.get("phase", "robot"),
                "submitted": e.get("dispatch", e.get("submitted")),
                "first": None,
                "begin": None,
                "end": None,
                "tokens": None,
                "cached": None,
                "tokens_in": None,
                "cancelled": False,
            }
        if e["kind"] == "worker":
            row = runs[e["id"]]
            if e["event"] == "begin":
                row["begin"] = e["at"]
            if e["event"] == "delta" and row["first"] is None:
                row["first"] = e["received"]
            if e["event"] in ("finish", "fault"):
                turn = e.get("turn", {})
                usage = turn.get("usage", {})
                row.update(
                    end=e["at"],
                    cancelled=e.get("cancelled", False),
                    tokens=usage.get("outputTokens"),
                    tokens_in=usage.get("inputTokens"),
                    cached=usage.get("cachedInputTokens"),
                )
    for seq, row in runs.items():
        if native:
            file = root / f"q{seq:03d}/reply.json"
            if file.exists():
                response = read(file)
                report = response["report"]
                row.update(
                    first=next(iter(response["times"]), None),
                    begin=report["started_ns"],
                    end=report["done_ns"],
                    tokens=len(response["ids"]),
                    tokens_in=report["prompt_tokens"],
                    cancelled=response.get("cancelled", False),
                )
                row["cache"] = report.get("cache")
                if isinstance(row["cache"], dict):
                    row["cached"] = row["cache"].get("cached_tokens")
                row["vision_hits"] = report.get("image_hits", 0)
        row["first_ms"] = ms(row["submitted"], row["first"])
        row["elapsed_ms"] = ms(row["begin"], row["end"])
    return list(runs.values())


def measure(root, score=None):
    config = read(root / "config.json")
    scene = config["scene"]
    native = scene == "libero"
    events, steps = rows(root / "events.jsonl"), rows(root / "steps.jsonl")
    if score is None:
        score = read(root / "summary.json")
    recordings = read(root / "speech.json")["utterances"]
    requests = [e for e in events if e["kind"] == "request"]
    utterances = {d["version"]: d for d in recordings}
    runs = queries(root, events, native)
    turns = []
    for r in requests:
        v = r["version"]
        voice = utterances.get(v, {})
        start, final = voice.get("start"), voice.get("final")
        onset = voice.get("onset_ns")
        partial = next(iter(voice.get("parts", [])), {})
        jobs = [d for d in runs if d["version"] == v]
        first = next((d["first"] for d in jobs if d["first"]), None)
        dispatch = jobs[0]["submitted"] if jobs else None
        line = next(
            (
                e
                for e in events
                if e.get("version") == v
                and (
                    (e["kind"] == "line" and e.get("move"))
                    or (e["kind"] == "motion" and native)
                )
            ),
            {},
        )
        complete_action = line.get("ns", line.get("received"))
        control = next(
            (
                s["begin"]
                for s in steps[1:]
                if s["owner"] == v and not s.get("hold", False)
            ),
            None,
        )
        direction = physical_direction(scene, v, steps, score)
        turns.append(
            {
                "version": v,
                "edit": v > 1,
                "first_partial_ms": ms(start, partial.get("at")),
                "onset_packet_ms": ms(start, onset),
                "onset_to_asr_ms": ms(onset, final),
                "onset_to_first_ms": ms(onset, first),
                "onset_to_action_ms": ms(onset, complete_action),
                "onset_to_control_ms": ms(onset, control),
                "onset_to_direction_ms": ms(onset, direction),
                "asr_ms": ms(start, final),
                "asr_flush_ms": ms(voice.get("end"), final),
                "accept_ms": ms(final, r["received"]),
                "dispatch_ms": ms(r["received"], dispatch),
                "ttft_ms": ms(dispatch, first) if native else None,
                "first_text_delta_ms": None if native else ms(dispatch, first),
                "final_to_first_ms": ms(final, first),
                "final_to_action_ms": ms(final, complete_action),
                "final_to_control_ms": ms(final, control),
                "request_to_control_ms": ms(r["received"], control),
                "speech_to_control_ms": ms(start, control),
                "final_to_direction_ms": ms(final, direction),
                "request_to_direction_ms": ms(r["received"], direction),
                "speech_to_direction_ms": ms(start, direction),
                "elapsed_to_motion_ms": ms(r["received"], complete_action),
            }
        )
    efforts = [(d["begin"], d["end"]) for d in runs if d["begin"] and d["end"]]
    active = [
        (s["begin"], s["end"]) for s in steps[1:] if s["owner"] and not s.get("hold")
    ]
    measured = [d for d in runs if d["tokens"] is not None and d["elapsed_ms"]]
    seconds = sum(d["elapsed_ms"] for d in measured) * 0.001
    tokens = sum(d["tokens"] for d in measured)
    pending = [e for e in events if e["kind"] in ("motion", "start")]
    begin, end = steps[0]["begin"], steps[-1]["end"]
    stale = 0
    for event in pending:
        when = event.get("ns", event.get("logged"))
        expected = max(
            (r["version"] for r in requests if r["received"] <= when), default=0
        )
        stale += event.get("owner", event["version"]) != expected
    return {
        "id": root.name,
        "scene": scene,
        "seed": config.get("seed"),
        "lang": config["lang"],
        "model": config["model"],
        "reverse": config.get(
            "reverse", None if config.get("command") == "live" else False
        ),
        "carry": config.get(
            "carry", None if config.get("command") == "live" else False
        ),
        **({"natural": True} if config.get("natural") else {}),
        **({"pose6d": True} if config.get("pose6d") else {}),
        **({"box": True} if config.get("box") else {}),
        **({"clear_release": True} if config.get("clear_release") else {}),
        **({"anchor_age": config["anchor_age"]} if "anchor_age" in config else {}),
        "mode": config.get("mode", "stream" if config.get("stream") else "serial"),
        "context": config.get("context", "native" if native else "explicit"),
        "passed": score.get("passed"),
        "steps": len(steps) - 1,
        "wall_s": round((end - begin) / 1e9, 6),
        "turns": turns,
        "motion": motion_stats(scene, steps),
        **(
            {
                "dual_arm": True,
                "team": bool(config.get("team")),
                "right_motion": motion_stats(scene, steps, right=True),
            }
            if config.get("dual_arm")
            else {}
        ),
        "overlap": overlap(efforts, active),
        "tokens_per_model_s": round(tokens / seconds, 3) if seconds else None,
        "metered_jobs": len(measured),
        "jobs": len(runs),
        "tokens": tokens if measured else None,
        "starts": len(pending),
        "stale_new_starts": stale,
        "discarded_moves": sum(e["kind"] == "discard" for e in events),
        "cancel_requests": sum(
            e["kind"] in ("cancel", "cancel_on_close") for e in events
        ),
        "cancelled_jobs": sum(d["cancelled"] for d in runs),
        "interrupted": sum(
            e["kind"] == "yield" or (e["kind"] == "start" and e["interrupted"])
            for e in events
        ),
        "gpu": gpu_samples(root, begin, end),
    }
