"""Rebuild the local-browser timing result from two independent clocks.

Timestamps are relative to the last request in server nanoseconds and to
navigation in Chromium milliseconds. The best-RTT midpoint is used only for
estimating frame age. No typed text, audio, cookies or browser profile needed.
"""

import json
import math
import re
from pathlib import Path

from streamrua.display import DISPLAY_CHOICES
from streamrua.program import parse, prefix_checkpoint
from tools.check_pairs import DESIGN, FIRST, ranks, require


def measure_action(action, rows, commit):
    """Check the first accepted line and every subsequent control reference."""
    weights = Path(__file__).resolve().parents[1] / "requirements/weights.json"
    require(
        action["weights"]
        == [json.loads(weights.read_text())["model.safetensors"]["sha256"]]
        and action["models"] == ["Fast-RUA-4B-SFT"]
        and action["replicas"] == 4,
        "Expected the reference 4B replicas",
    )
    accepted = {}
    for seq, index, stamp, text in action["calls"]:
        parse(text)
        lines = accepted.setdefault(seq, [])
        require(
            index == len(lines) and (not lines or lines[-1][0] <= stamp),
            "Arm line order",
        )
        lines.append((stamp, text))
    seq = action["seq"]
    require(
        len(accepted) == 2 and rows[commit]["line"] == [seq, 0] and seq in accepted,
        "Expected the initial and corrected programs",
    )
    require(rows[FIRST]["line"], "Missing initial line")
    original = rows[FIRST]["line"][0]
    require(original != seq, "Expected an actual program switch")
    last = {original: -1, seq: -1}
    grip, waypoint = -1, None
    for step in range(FIRST, len(rows)):
        row = rows[step]
        if row["phase"] == "paused":
            require(
                row["line"] is None and row["grip"] == grip,
                "Unexpected motion during pause",
            )
            continue
        owner = original if step < commit else seq
        line = row["line"]
        require(
            line
            and owner in accepted
            and line[0] == owner
            and 0 <= line[1] < len(accepted[owner])
            and 0 <= line[1] - last[owner] <= 1
            and accepted[owner][line[1]][0] <= row["begin"],
            f"Missing, premature or obsolete arm instruction at step {step}",
        )
        last[owner] = line[1]
        call = parse(accepted[owner][line[1]][1])
        if call.op == "goto":
            waypoint = [x / 1000 for x in call.xyz_mm]
        else:
            require(call.op in {"open", "close"}, "Move after end")
            grip = 1 if call.op == "close" else -1
        require(
            row["waypoint"] == waypoint and row["grip"] == grip,
            f"Control differs from decoded line at step {step}",
        )
    c = action["clocks"]
    first, move = accepted[seq][0]
    require(
        parse(move).op == "goto"
        and c["snapshot"] <= c["forward_start"]
        and 0
        <= c["queued"]
        <= c["assigned"]
        <= c["forward_start"]
        <= c["forward_end"]
        <= c["returned"]
        <= first
        <= c["received_action"]
        <= c["validation"]
        <= rows[commit]["begin"],
        "Out-of-order motion handover",
    )
    return dict(
        first_call=move,
        returned_ms=c["returned"] / 1e6,
        validated_ms=c["validation"] / 1e6,
        commit_ms=rows[commit]["begin"] / 1e6,
        ready_to_commit_ms=(rows[commit]["begin"] - c["returned"]) / 1e6,
        frames_in_forward=[
            i
            for i, r in enumerate(rows)
            if c["forward_start"] <= r["begin"] <= r["end"] <= c["forward_end"]
        ],
    )


def measure(sample):
    rows = sample["control"]
    frames = sample["frames"]
    test = sample["test"]
    require(test in {"text", "voice", "pause", "burst"}, "Unknown browser test")
    display_ms = sample.get("display_ms")
    if display_ms is not None:
        require(
            type(display_ms) is int and display_ms in DISPLAY_CHOICES,
            "Unknown display buffer",
        )
    require(
        len(rows) > FIRST and FIRST < sample["commit"] < len(rows),
        "Missing control data",
    )
    require(
        all(
            a["begin"] <= a["end"] <= b["begin"] <= b["end"]
            for a, b in zip(rows, rows[1:])
        ),
        "Control clock order",
    )
    start = max((i for i, r in enumerate(rows) if r["begin"] <= 0), default=-1)
    commit = sample["commit"]
    require(FIRST <= start < commit < len(rows), "Correction did not precede commit")
    version = rows[commit]["v"]
    require(
        rows[start]["target"] == "orange_juice_1"
        and rows[commit]["target"] == "milk_1"
        and version == sample["version"]
        and all(r["v"] < version for r in rows[:commit])
        and all(r["v"] == version for r in rows[commit:]),
        "Revision or version mismatch",
    )
    turn = None
    for i in range(commit, len(rows)):
        before, after = rows[i - 1], rows[i]
        if after["phase"] != "approach":
            break
        if before["milk"] - after["milk"] > 0.001 and after["juice"] > before["juice"]:
            turn = i
            break
    require(
        turn is not None and turn + 5 < len(rows), "Missing turn or follow-up steps"
    )
    require(all(0 <= f["step"] < len(rows) for f in frames), "Unexpected frame number")
    for f in frames:
        row = rows[f["step"]]
        require(
            abs(f["begin"] - row["begin"]) <= 4
            and all(f[k] == row[k] for k in ("v", "phase", "target", "line")),
            "Frame metadata does not match this run",
        )
        require(
            0 <= f["seen"] <= f["load"] <= f["draw"] <= f.get("present", math.inf)
            and math.isfinite(f.get("present", f["draw"])),
            "Browser clock order",
        )
    require(
        sample["sync"] and all(0 <= a <= b for a, b, _ in sample["sync"]),
        "Invalid midpoint samples",
    )
    begin, end, server = min(sample["sync"], key=lambda s: s[1] - s[0])
    offset = server - (begin + end) / 2

    def segment(first, last):
        subset = [f for f in frames if first <= f["step"] <= last]
        ids = [f["step"] for f in subset]

        def gap(k):
            return ranks(
                b[k] - a[k] for a, b in zip(subset, subset[1:]) if k in a and k in b
            )

        return dict(
            start=first,
            end=last,
            n=len(ids),
            in_order=ids == sorted(set(ids)),
            ordered_clocks=all(
                a[k] <= b[k]
                for a, b in zip(subset, subset[1:])
                for k in ("seen", "load", "draw", "present")
                if k in a and k in b
            ),
            missing=sorted(set(range(first, last + 1)) - set(ids)),
            loaded=gap("load"),
            draw=gap("draw"),
            presented=gap("present"),
            age_ms=ranks(
                f["present"] + offset - f["begin"] / 1e6
                for f in subset
                if "present" in f
            ),
            missing_callbacks=[f["step"] for f in subset if "present" not in f],
        )

    window = segment(start, turn + 5)
    full = segment(FIRST, len(rows) - 1)
    seen = next((f for f in frames if f["step"] == turn), {})
    key = sample["key"]
    delay, speech = {}, {}
    if test in {"text", "pause", "burst"}:
        require(key is not None and key >= 0, "Missing Enter key")
        delay = {k: seen[k] - key for k in ("load", "draw", "present") if k in seen}
        require(all(v >= 0 for v in delay.values()), "Control appeared before input")
    elif sample["audio"] and "present" in seen:
        a = sample["audio"]
        require(
            key is None
            and 0 <= a["press"] < a["release"] <= a["visible"]
            and a["release"] <= seen["present"]
            and a["server_end"] <= a["server_final"] <= 0
            and a["chunks"] > 0
            and 0 < a["duration"] <= 30000,
            "Incorrect voice clocks",
        )
        speech = dict(
            audio_ms=a["duration"],
            chunks=a["chunks"],
            partials=a["partials"],
            server_end_to_final_ms=(a["server_final"] - a["server_end"]) / 1e6,
            server_final_to_turn_ms=(rows[turn]["end"] - a["server_final"]) / 1e6,
            client_release_to_final_seen_ms=a["visible"] - a["release"],
            client_release_to_turn_frame_ms=seen["present"] - a["release"],
            client_press_to_turn_frame_ms=seen["present"] - a["press"],
        )
        if "first_sample" in a:
            require(
                a["press"] <= a["first_sample"] <= a["release"],
                "Sample outside the push-to-talk interval",
            )
            speech.update(
                client_press_to_first_sample_ms=a["first_sample"] - a["press"],
                fixture_transcript_exact=a["exact"],
            )
    if test == "pause":
        owners = [row["v"] for row in rows[FIRST:commit]]
        require(
            version == 4
            and set(owners) == {1, 2, 3}
            and owners == sorted(owners)
            and all(
                (r["phase"] == "paused") == (r["v"] == 2) for r in rows[FIRST:commit]
            ),
            "Expected a pause and a resume before the correction",
        )
    burst = {}
    if test == "burst":
        requests = sample["requests"]
        require(
            [n for n, _ in requests] == [1, 2, 3, 4]
            and requests[-1][1] == 0
            and all(a[1] < b[1] for a, b in zip(requests, requests[1:])),
            "Burst needs four distinct requests",
        )
        require(
            all(r["v"] == 1 for r in rows[FIRST:commit]) and version == 4,
            "A superseded edit took control",
        )
        latest = dict(requests)
        require(
            all(
                1 < old < new <= version and latest[new] <= stamp
                for old, new, stamp in sample["retired"]
            ),
            "Incorrect cancellation clock",
        )
        burst = dict(
            edits_ms=[t / 1e6 for _, t in requests[1:]],
            cancelled_before_motion=[old for old, _, _ in sample["retired"]],
        )
        if sample.get("partial"):
            require(
                all(
                    1 < old < new <= version
                    and latest[new] <= stamp
                    and prefix_checkpoint(n)
                    for old, new, stamp, n in sample["partial"]
                ),
                "Invalid prefix cancellation",
            )
            burst["cancelled_during_motion_decode"] = [
                [old, n] for old, _, _, n in sample["partial"]
            ]
    target = DESIGN["expect"]
    action = (
        measure_action(sample["action"], rows, commit) if "action" in sample else None
    )
    smooth = bool(
        sample["case_pass"]
        and sample.get("driver_complete", True)
        and sample["final_milk"]
        and not sample["faults"]
        and not sample["errors"]
        and window["in_order"]
        and window["ordered_clocks"]
        and len(window["missing"]) <= target["separate_local_browser_dropped_frames"]
        and not window["missing_callbacks"]
        and all(
            window[k]["n"] == window["n"] - 1
            and window[k]["n"] > 0
            and window[k]["max"] <= target["separate_local_browser_max_frame_gap_ms"]
            for k in ("loaded", "draw", "presented")
        )
    )
    return dict(
        run=sample["run"],
        browser=sample["browser"],
        **({"display_ms": display_ms} if display_ms is not None else {}),
        viewport=sample["viewport"],
        test=test,
        text_window_pass=bool(smooth and delay),
        speech_window_pass=bool(smooth and speech),
        speech=speech,
        **({"action": action} if action else {}),
        **({"burst": burst} if burst else {}),
        full_capture_complete=bool(
            full["in_order"]
            and full["ordered_clocks"]
            and not full["missing"]
            and not full["missing_callbacks"]
        ),
        window=window,
        full=full,
        turn_step=turn,
        physics_turn_ms=rows[turn]["end"] / 1e6,
        key_to_turn_frame_ms=delay,
        best_rtt_ms=end - begin,
        age_method="minimum-RTT midpoint, estimate from server step begin to following rAF",
        clock_samples=len(sample["sync"]),
        faults=sample["faults"],
        errors=sample["errors"],
    )


def audit_browser(folder, *, strict=True):
    """Replay each exported timing report, including failed presentation tests."""
    tests = ("text", "voice", "pause", "burst")
    passing = {name: [] for name in tests}
    seen = set()
    for path in sorted(folder.glob("*.json")):
        payload = json.loads(path.read_text())
        sample = payload["sample"]
        run, test = sample["run"], sample["test"]
        require(
            run not in seen
            and test in tests
            and path.stem == run
            and re.fullmatch(r"\d{8}-\d{6}-live-stream-4-[A-Za-z0-9_-]+", run)
            and re.fullmatch(r"[0-9a-f]{64}", sample["runtime"])
            and sample["mode"] == "stream-4"
            and sample["policy"] == "arm"
            and "action" in sample
            and type(sample["driver_complete"]) is bool,
            "Expected a distinct direct-control browser run",
        )
        seen.add(run)
        report = measure(sample)
        require(payload["report"] == report, f"Browser timing mismatch in {run}")
        field = "speech_window_pass" if test == "voice" else "text_window_pass"
        if report[field]:
            passing[test].append(run)
    if strict:
        require(
            passing["text"] and passing["voice"],
            "Live keyboard and microphone checks required",
        )
    return dict(trials=len(seen), passed=passing)


def presentation(folder):
    """Reduce audited samples for the gallery, preserving both independent clocks."""
    audit_browser(folder, strict=False)
    views = []
    for path in sorted(folder.glob("*.json")):
        record = json.loads(path.read_text())
        s, r = record["sample"], record["report"]
        window = r["window"]
        voice = s["test"] == "voice"
        anchor = s["audio"]["release"] if voice and s["audio"] else s["key"]
        frames = {f["step"]: f for f in s["frames"]}
        lines = {(seq, index): text for seq, index, _, text in s["action"]["calls"]}
        steps = []
        for step in range(window["start"], window["end"] + 1):
            control = s["control"][step]
            frame = frames.get(step, {})
            callback = frame.get("present")
            steps.append(
                dict(
                    step=step,
                    version=control["v"],
                    call=lines.get(tuple(control["line"] or ())),
                    physical_ms=control["end"] / 1e6,
                    visible_ms=callback - anchor
                    if callback is not None and anchor is not None
                    else None,
                )
            )
        views.append(
            dict(
                run=s["run"],
                browser=s["browser"],
                display_ms=s.get("display_ms"),
                test=s["test"],
                passed=r["speech_window_pass" if voice else "text_window_pass"],
                commit=s["commit"],
                turn=r["turn_step"],
                steps=steps,
                first_action_ms=r["action"]["returned_ms"],
                commit_ms=r["action"]["commit_ms"],
                presented_max=window["presented"]["max"],
                full_max=r["full"]["presented"]["max"],
                observed=len({n["step"] for n in steps if n["visible_ms"] is not None}),
                age_ms=window["age_ms"]["p50"],
                full_complete=r["full_capture_complete"],
                speech=r["speech"],
                burst=r.get("burst"),
            )
        )
    return views


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Build the local gallery view from browser-report exports."
    )
    parser.add_argument(
        "folder", type=Path, help="Folder with RUN_ID.json measurement exports"
    )
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = presentation(args.folder)
    require(data, "No browser reports found")
    with args.output.open("x", encoding="utf8") as f:
        print(
            "window.PRESENTATION="
            + json.dumps(data, separators=(",", ":"), allow_nan=False)
            + ";",
            file=f,
        )
