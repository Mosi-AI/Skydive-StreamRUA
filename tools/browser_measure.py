"""Rebuild the local-browser timing result from two independent clocks.

Timestamps are relative to the last request in server nanoseconds and to
navigation in Chromium milliseconds. The best-RTT midpoint is used only for
estimating frame age. No typed text, audio, cookies or browser profile needed.
"""

import math

from tools.check_pairs import DESIGN, FIRST, ranks, require


def measure(sample):
    rows = sample["control"]
    frames = sample["frames"]
    test = sample["test"]
    require(test in {"text", "voice", "pause", "burst"}, "Unknown browser test")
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
    target = DESIGN["expect"]
    smooth = bool(
        sample["case_pass"]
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
        viewport=sample["viewport"],
        test=test,
        text_window_pass=bool(smooth and delay),
        speech_window_pass=bool(smooth and speech),
        speech=speech,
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
