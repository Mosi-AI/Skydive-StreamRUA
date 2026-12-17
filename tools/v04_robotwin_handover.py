"""Trace a filmed change of destination to measured states and raw commands."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

from streamrua.bench.audit import read, require, rows
from streamrua.v04.robotwin.score import SUBSTEPS, TRANSFER, TURN_DELTA
from tools.v04_robotwin_replay import _visits
from tools.v04_robotwin_report import episode, ms


def cooperative_motion(steps, starts, score):
    """Document the different loads and measured overlap during each LR command."""
    synchronized = []
    for first, event in starts.items():
        if not event["line"].startswith("MOVE LR "):
            continue
        last = first
        while (
            last + 1 < len(steps) and not steps[last]["done"] and last + 1 not in starts
        ):
            last += 1
        require(
            all(
                not sample["hold"] and sample["line"] == event["line"]
                for sample in steps[first : last + 1]
            ),
            "Dual drive interrupted without an attributed replacement",
        )
        displacement = []
        for i in range(first, last + 1):
            a, b = steps[i - 1]["state"], steps[i]["state"]
            displacement.append(
                [math.dist(a[k][:3], b[k][:3]) for k in ("eef", "right_eef")]
            )
        synchronized.append(
            {
                "line": event["line"],
                "response": f"q{event['seq']:03d}/output.txt",
                "version": event["version"],
                "first_tick": first,
                "last_tick": last,
                "simultaneous_motion_ticks": sum(
                    min(pair) > TURN_DELTA for pair in displacement
                ),
                "tcp_travel_mm": {
                    key: round(1000 * sum(d), 4)
                    for key, d in zip(
                        ("left", "right"), zip(*displacement), strict=True
                    )
                },
            }
        )
    loads = []
    for interval, row in (
        ((0, score["third_speech_step"]), score),
        ((score["third_speech_step"], len(steps) - 1), score["second_transfer"]),
    ):
        obj = row["object"]
        start, end = interval
        height = steps[start]["state"]["objects"][obj][2]
        lifted = [
            i
            for i in range(start, end + 1)
            if steps[i]["state"]["objects"][obj][2] - height >= TRANSFER
        ]
        require(
            lifted
            and row["bilateral_substeps"]
            == row["transfer_substeps"]
            == (lifted[-1] - lifted[0] + 1) * SUBSTEPS,
            "Bilateral contact interval differs",
        )
        loads.append(
            {
                "object": obj,
                "arm": row["carrier"],
                "destination": row["destination"],
                "bilateral_substeps": row["bilateral_substeps"],
                "transfer_step_interval": [lifted[0], lifted[-1]],
                "last_finger_contact_step": row["last_finger_contact_step"],
                "settled_edge_clearance_mm": round(
                    1000 * row["settled_edge_clearance_m"], 4
                ),
                "peak_lift_mm": round(1000 * row["peak_lift_m"], 4),
            }
        )
    return {"loads": loads, "synchronized": synchronized}


def describe(root, *, team=False):
    run = episode(root)
    require(
        run["passed"]
        and (
            run.get("team")
            if team
            else not run.get("dual_arm") and run["v2"]["interrupted"]
        ),
        "Select a completed team trial or a direct one-arm interruption",
    )
    events = rows(root / "events.jsonl")
    steps = rows(root / "steps.jsonl")
    starts = _visits(root, events)
    takeover = run["takeover_step"]
    first = max(i for i in starts if i < takeover)
    previous, revised = starts[first], starts[takeover]
    require(
        previous["version"] == 1 and revised["version"] == 2,
        "Handover attribution failed",
    )
    total = int(previous["line"].split()[-1])
    remaining = max(0, total - (takeover - first))
    require(
        remaining == run["transport"]["prior_ticks_left_at_takeover"],
        "Old command duration differs",
    )
    origin = steps[first - 1]["state"]

    def displacement(i):
        require(first <= i < takeover, "Old MOVE did not span the edit")
        state = steps[i]["state"]
        block = state["objects"]["red"][0] - origin["objects"]["red"][0]
        key = "right_eef" if run.get("carrier") == "right" else "eef"
        tcp = state[key][0] - origin[key][0]
        return {
            "step": i,
            "executed_ticks": min(i - first + 1, total),
            "block_delta_x_mm": round(1000 * block, 4),
            "tcp_delta_x_mm": round(1000 * tcp, 4),
        }

    requests = [e for e in events if e["kind"] == "request"]
    accepted = requests[1]["received"]
    dispatches = [e for e in events if e["kind"] == "dispatch"]
    index = next(i for i, e in enumerate(dispatches) if e["version"] == 2)
    edit = dispatches[index]
    last = dispatches[index - 1]
    require(last["version"] == 1, "No preceding model view")
    packet = read(root / f"q{edit['seq']:03d}/input.json")
    fresh = not packet.get("anchor")
    views = []
    for event in dispatches:
        doc = read(root / f"q{event['seq']:03d}/input.json")
        new = not doc.get("anchor") and event["captured"] >= event["started"]
        views.append(
            {
                "request": event["seq"],
                "sample_step": event["step"],
                "image_step": doc.get("image_step", event["step"]),
                "transmitted": doc.get("wire_image", "input.png"),
                "encoding_start_to_finish_ms": ms(
                    doc["encoding_begin"], doc["encoding_end"]
                ),
                "capture_after_reset_ms": ms(steps[0]["end"], event["captured"]),
                "capture_relative_to_edit_acceptance_ms": ms(
                    accepted, event["captured"]
                ),
                "readback_ms": ms(event["started"], event["captured"]) if new else None,
                "image_age_at_submission_ms": ms(event["captured"], event["submitted"]),
            }
        )
    intervals = [
        ms(steps[i]["begin"], steps[i + 1]["begin"])
        for i in range(run["speech_step"], takeover)
    ]
    report = {
        "episode": run["episode"],
        "receipt_sha256": run["hashes_sha256"],
        "transcripts": run["transcripts"],
        "old_command": previous["line"],
        "old_response": f"q{previous['seq']:03d}/output.txt",
        "old_first_tick": first,
        "at_clip_start": displacement(run["speech_step"]),
        "at_first_audible_packet": displacement(run["transport"]["audible_step"]),
        "at_asr_final": displacement(run["transport"]["asr_final_step"]),
        "at_acceptance": displacement(run["accepted_step"]),
        "before_takeover": displacement(takeover - 1),
        "ticks_left": remaining,
        "new_command": revised["line"],
        "new_response": f"q{revised['seq']:03d}/output.txt",
        "new_first_tick": takeover,
        "confirmed_turn": run["turn_step"],
        "edit_tick_median_ms": round(statistics.median(intervals), 3),
        "edit_tick_max_ms": max(intervals),
        "prior_frame_age_at_edit_ms": ms(last["captured"], edit["started"]),
        "fresh_at_edit": fresh,
        "readback_at_edit_ms": ms(edit["started"], edit["captured"]) if fresh else None,
        "submission_ms": run["v2"]["dispatch_ms"],
        "accepted_to_control_ms": run["v2"]["takeover_ms"],
        "asr_final_to_control_ms": run["v2"]["final_to_control_ms"],
        "audible_to_control_ms": run["v2"]["audible_to_control_ms"],
        "accepted_to_turn_ms": run["turn_ms"],
        "views": views,
    }
    if team:
        held = steps[first + total : takeover]
        require(all(s["hold"] for s in held), "Unattributed drive after MOVE")
        report.update(
            interrupted=run["v2"]["interrupted"],
            hold_ticks=len(held),
            at_last_old_tick=displacement(min(takeover, first + total) - 1),
            carrier_control=run["v2"]["carrier_control"],
            third_speech_step=run["third_speech_step"],
            third_acceptance_step=requests[2]["step"],
            third_carrier_control=run["v3"]["carrier_control"],
            final_step=len(steps) - 1,
            **cooperative_motion(steps, starts, read(root / "summary.json")),
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--team", action="store_true")
    parser.add_argument("episodes", type=Path, nargs="+")
    args = parser.parse_args()
    report = {
        "scope": (
            "Selected two-load trials. Signed X displacements are relative to the "
            "tick before the original MOVE. Positive X points viewer-left. "
            "The previous command may finish before replacement. Synchronized "
            "motion requires both tool centers to travel over 0.1 mm in one tick."
            if args.team
            else "Selected direct handovers. Each signed X displacement is relative to "
            "the tick before the interrupted MOVE started. Positive X points viewer-left. "
            "Readback ends when an RGB-D sample has been acquired and the RGB copy "
            "is ready. A cached sample has no new readback. The first frame was "
            "warmed at startup. Submission precedes completion of background encoding."
        ),
        "episodes": [describe(root, team=args.team) for root in args.episodes],
    }
    print(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
