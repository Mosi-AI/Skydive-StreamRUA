"""Derive the serial/streaming experiment and single-run telemetry independently.

The two sets use different recordings. No latency or speedup is inferred by
comparing a gallery task with a control from a different experimental run.
"""

from __future__ import annotations

import argparse
import json
from itertools import pairwise
from statistics import median

from streamrua.bench.recorder import hashfile
from streamrua.v05.audit import demand, load
from streamrua.v05.ledger import BASE
from streamrua.v05.timing import displacement, duration, shared, union

ORDER = ("juice", "redirect", "car", "milk", "team", "shampoo")
DOCS = BASE / "docs"
OUT = DOCS / "v05/demos"


def serial_study(docs):
    source = docs / "data/comparison.json"
    pairs = load(source)["pairs"]
    demand([p["seed"] for p in pairs] == list(range(16, 28)), "Incomplete matched set")
    seen = set()
    result = {"source_sha256": hashfile(source), "pairs": len(pairs)}
    for mode in ("serial", "stream"):
        group = [row[mode] for row in pairs]
        for r in group:
            demand(
                r["episode"] not in seen
                and 0 <= r["recognition"] <= r["move"] <= r["control"] <= r["turn"]
                and abs(r["control_ns_from_onset"] / 1e6 - r["control"]) < 0.001,
                "Unexpected clock or duplicate episode",
            )
            seen.add(r["episode"])
        result[mode] = {
            "successes": sum(r["passed"] for r in group),
            "stale_starts": sum(r["stale"] for r in group),
            "median_from_onset_ms": {
                k: round(median(r[k] for r in group), 5)
                for k in ("recognition", "move", "control", "turn")
            },
            # Measure inside each run before computing the median.
            "median_after_asr_ms": round(
                median(r["control"] - r["recognition"] for r in group), 5
            ),
        }
    a, b = (result[m]["median_from_onset_ms"]["control"] for m in ("serial", "stream"))
    result["control_reduction_pct"] = round(100 * (1 - b / a), 2)
    return result


def observations(docs, key):
    path = docs / "v05/demos" / key
    trace, audit = (load(path / (s + ".json")) for s in ("trace", "audit"))
    demand(
        trace["key"] == audit["key"] == key and trace["source"] == audit["source"],
        "Recording mismatch",
    )
    ticks = trace["packets"]
    motion = []
    for prev, row in pairwise(ticks):
        lo, hi = prev[1], row[1]
        demand(
            prev[0] + 1 == row[0] and lo <= row[9] <= hi and hi > lo,
            "Nonmonotone controls",
        )
        if displacement(arm(prev), arm(row)) >= 3 * (hi - lo):
            motion.append([lo, hi])
    motion = union(motion)
    requests = union(
        (max(q["start"], 0), q["end"]) for q in trace["models"] if q["end"] > 0
    )
    overlap = duration(shared(motion, requests))
    demand(
        trace["motion"] == motion
        and trace["model"] == requests
        and abs(overlap - audit["metrics"]["overlap_s"]) < 1e-7,
        "Timeline does not match measured displacements",
    )
    demand(duration(requests) > 0, "Empty model track")
    first = next(row[9] for row in ticks if not row[7])
    segments = shared(motion, [[first, ticks[-1][1]]])
    pauses = [b[0] - a[1] for a, b in pairwise(segments) if b[0] - a[1] >= 0.5]
    responses = []
    for v, r in zip(trace["audio"], audit["response"], strict=True):
        version = v["v"]
        demand(version == r["version"], "Wrong speech response")
        control = next((p for p in ticks if p[8] == version and not p[7]), None)
        for field, i in (("final_to_tick_ms", 9), ("final_to_solver_ms", 10)):
            demand(
                (control is None and r[field] is None)
                or (
                    control is not None
                    and abs((control[i] - v["final"]) * 1000 - r[field]) < 1e-5
                ),
                "Inconsistent takeover time",
            )
        responses.append(
            {
                "version": version,
                "final_to_tick_ms": r["final_to_tick_ms"],
                "final_to_solver_ms": r["final_to_solver_ms"],
            }
        )
    return {
        "key": key,
        "source": trace["source"],
        "model": audit["model"],
        "success": audit["success"],
        "length_s": round(trace["length"], 5),
        "request_s": round(duration(requests), 5),
        "motion_s": round(duration(motion), 5),
        "overlap_s": round(overlap, 5),
        "overlap_pct": round(100 * overlap / duration(requests), 6),
        "pauses_ge_500ms": len(pauses),
        "longest_pause_s": round(max(pauses, default=0), 5),
        "responses": responses,
    }


def arm(packet):
    point = [*(1000 * v for v in packet[2]), packet[3]]
    if len(packet) > 11:
        point.extend([*(1000 * v for v in packet[11]), packet[12]])
    return point


def compute(docs=DOCS):
    catalog = load(docs / "v05/demos/library.json")
    return {
        "serial_study": serial_study(docs),
        "episodes": [observations(docs, k) for k in catalog["available"]],
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    if cli.parse_args().check:
        demand(compute() == load(OUT / "comparison.json"), "Comparison changed")
    else:
        print(json.dumps(compute(), indent=2, allow_nan=False))
