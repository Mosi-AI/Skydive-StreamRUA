"""Extract aligned *measured* 3-D motion from three portable traces."""

import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from streamrua.audit import FIRST, timeline, trajectory
from streamrua.evidence import encode, save
from streamrua.replay import require
from tools.traces import TRACE_DIR, load

MODES = ("straight", "cut", "D01")


def aligned(traces):
    """Use the same physical step numbers, preserving independent wall clocks."""
    target = traces["D01"]
    change = timeline(target["steps"], target["events"])[1]
    lo, hi = change["step"], change["turn_step"] + 5
    anchor = target["steps"][: lo + 1]
    series = {}
    for label in MODES:
        record = traces[label]
        rows = record["steps"]
        require(record["metadata"]["speed"] == "auto", "Need equal control speed")
        require(record["source_sha256"] == target["source_sha256"], "Source mismatch")
        require(
            all(
                all(
                    r[key] == a[key] for key in ("state_sha256", "action", "rgb_sha256")
                )
                for r, a in zip(rows[: lo + 1], anchor, strict=True)
            ),
            "The approach differs before the revision",
        )
        movements = timeline(rows, record["events"])
        revision = movements[1] if len(movements) == 2 else None
        if label != "straight":
            require(
                revision
                and revision["step"] == lo
                and lo < revision["commit_step"] <= revision["turn_step"] <= hi,
                "Revision falls outside the aligned window",
            )
        else:
            require(len(movements) == 1, "Unexpected revision in straight run")
        window = rows[lo : hi + 1]
        origin = revision["received_ns"] if revision else rows[lo]["end_ns"]

        def sample(r, origin=origin):
            return [
                r["step"],
                round((r["end_ns"] - origin) / 1e6, 3),
                round(1000 * math.hypot(*r["velocity"]), 5),
                round(math.hypot(*r["acceleration"]), 6),
                round(math.hypot(*r["jerk"]), 6),
                *[round(x * 1000, 4) for x in r["eef"]],
            ]

        series[label] = dict(
            run=record["run"],
            commit=revision["commit_step"] if revision else None,
            turn=revision["turn_step"] if revision else None,
            turn_ms=revision["turn_ms"] if revision else None,
            extra_old_mm=1000 * revision["extra_old_m"] if revision else None,
            full=trajectory(rows[FIRST:]),
            aligned=trajectory(window),
            samples=[sample(r) for r in window],
        )
    hand = next(
        e for e in target["events"] if e["event"] == "handover" and e["version"] == 2
    )
    return dict(
        format="streamrua.motion.v1",
        columns=[
            "step",
            "end_ms",
            "speed_mm_s",
            "acceleration_m_s2",
            "jerk_m_s3",
            "x_mm",
            "y_mm",
            "z_mm",
        ],
        start=lo,
        end=hi,
        series=series,
        hz=target["metadata"]["hz"],
        join=hand["join"],
        initial_state_sha256=anchor[-1]["state_sha256"],
    )


def write(trace_dir=TRACE_DIR, folder=None):
    result = aligned({label: load(label, trace_dir) for label in MODES})
    dest = folder or trace_dir.parent
    save(dest / "motion.json", result)
    with (dest / "motion.js").open("x", encoding="utf8") as script:
        script.write("window.MOTION=" + encode(result) + ";\n")
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--traces", type=Path, default=TRACE_DIR)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    write(args.traces, args.output)
