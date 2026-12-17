"""Recompute the v0.4 / v0.5 observations from portable, ordered telemetry.

Compare the first physical *control tick* owned by the edited utterance. Never
substitute a model or parser timestamp. These are paired examples, not trials
with randomized order or repeated independent seeds.
"""

from __future__ import annotations

import argparse
import json
from itertools import pairwise
from pathlib import Path
from statistics import median

from streamrua.bench.recorder import hashfile
from streamrua.v05.audit import demand, load, rows
from streamrua.v05.ledger import BASE
from streamrua.v05.timing import displacement, duration, shared, union

ORDER = ("juice", "redirect", "car", "milk", "team", "shampoo")
DOCS = BASE / "docs"
OUT = DOCS / "v05/demos"
MAIN = "7d99668"


def right_arm(archive, output):
    """The original public file stores only left-arm coordinates. Bind by tick."""
    team = load(DOCS / "data/team.json")
    steps = archive / "steps.jsonl"
    checksum = hashfile(steps)
    demand(
        archive.name == team["episode"]
        and load(archive / "hashes.json")["steps.jsonl"] == checksum,
        "Unverified source episode",
    )
    samples = rows(steps)
    t0 = samples[0]["end"]
    extra = []
    for i, (rec, public) in enumerate(zip(samples, team["steps"], strict=True)):
        state = rec["state"]
        left = [*(1000 * x for x in state["eef"]), state["opening_mm"]]
        demand(
            i == rec["frame"] == state["step"]
            and (rec["end"] - t0) / 1e6 == public[0]
            and (rec["begin"] - t0) / 1e6 == public[1]
            and [rec["owner"], rec["seq"], rec["hold"]] == public[3:6]
            and [round(x, 4) for x in left] == public[6:10],
            f"Different physical trace at {i}",
        )
        extra.append(
            [
                round(x, 4)
                for x in [
                    *(1000 * x for x in state["right_eef"]),
                    state["right_opening_mm"],
                ]
            ]
        )
    with output.open("x", encoding="utf8") as out:
        json.dump(
            {
                "episode": archive.name,
                "steps_sha256": checksum,
                "aligned_with": hashfile(DOCS / "data/team.json"),
                "columns": ["right_x_mm", "right_y_mm", "right_z_mm", "right_gap_mm"],
                "steps": extra,
            },
            out,
            separators=(",", ":"),
        )
        out.write("\n")


def measurements(ticks, jobs, start):
    """Use the same threshold and adjacent host samples on both sides."""
    active = []
    for (_, t, a, *_), (begin, end, b, *_) in pairwise(ticks):
        demand(t <= begin <= end and end > t, "Nonmonotone controls")
        # Some older loops suspended the physics clock between model calls.
        # Exclude any unsampled gap > 0.5 s before the next control begins.
        lo = max(start, begin if begin - t > 0.5 else t)
        if end > lo and displacement(a, b) >= 3 * (end - lo):
            active.append([lo, end])
    motion = union(active)
    request = union(jobs)
    moving = shared(motion, request)
    first = next(t[0] for t in ticks if t[3] and not t[4])
    bounded = shared(motion, [[first, ticks[-1][1]]])
    gaps = [y[0] - x[1] for x, y in pairwise(bounded) if y[0] - x[1] >= 0.5]
    return {
        "request_s": round(duration(request), 5),
        "motion_s": round(duration(motion), 5),
        "overlap_s": round(duration(moving), 5),
        "overlap_pct": round(100 * duration(moving) / duration(request), 3),
        "gaps_over_half_second": len(gaps),
        "longest_gap_s": round(max(gaps, default=0.0), 5),
        "in_motion_pct": round(
            100 * duration(bounded) / (bounded[-1][1] - bounded[0][0]), 3
        ),
    }


def baseline(docs, key):
    src = docs / f"data/{key}.json"
    old = load(src)
    extra = None
    if key == "team":
        right = load(docs / "v05/demos/previous-arm.json")
        demand(
            right["aligned_with"] == hashfile(src)
            and right["episode"] == old["episode"]
            and len(right["steps"]) == len(old["steps"]),
            "Right-arm alignment",
        )
        extra = right["steps"]
    ticks = [
        (r[1] / 1000, r[0] / 1000, r[6:10] + (extra[i] if extra else []), r[3], r[5])
        for i, r in enumerate(old["steps"])
    ]
    jobs = [(r["begin"] / 1000, r["end"] / 1000) for r in old["jobs"]]
    stats = measurements(ticks, jobs, old["voices"][0]["onset"] / 1000)
    return old, ticks, stats


def current(data):
    ticks = []
    for i, r in enumerate(data["packets"]):
        demand(r[0] == i, "Missing control tick")
        point = [*(1000 * v for v in r[2]), r[3]]
        if len(r) > 11 and data["key"] == "team":
            point.extend([*(1000 * v for v in r[11]), r[12]])
        ticks.append((r[9], r[1], point, r[8], r[7]))
    jobs = [(r["start"], r["end"]) for r in data["models"] if r["kind"] != "prefill"]
    return ticks, measurements(ticks, jobs, data["audio"][0]["onset"])


def compare(docs, key):
    root = docs / "v05/demos" / key
    d = load(root / "trace.json")
    audit = load(root / "audit.json")
    orig = next(r for r in load(docs / "data/episodes.json") if r["id"] == key)
    old, a, first = baseline(docs, key)
    b, second = current(d)
    demand(d["key"] == key and audit["source"] == d["source"], "Episode mismatch")
    edits = []
    for o, n, r in zip(old["voices"], d["audio"], audit["response"], strict=True):
        v = n["v"]
        demand(
            v == o["version"] == r["version"] and n["pcm_sha256"] == o["pcm_sha256"],
            "Different audio input",
        )
        before = next(t[0] for t in a if t[3] == v and not t[4]) * 1000
        after = next((t[0] * 1000 for t in b if t[3] == v and not t[4]), None)
        demand(
            abs(o["control"] - before) < 1e-5, "Different baseline control definition"
        )
        if after is not None:
            demand(
                abs(after - 1000 * n["final"] - r["final_to_tick_ms"]) < 1e-5,
                "Different new control definition",
            )
        if v == 2 or (v == 3 and key in ("juice", "milk")):
            edits.append(
                {
                    "v": v,
                    "pcm": n["pcm_sha256"],
                    "old_final_ms": round(before - o["final"], 3),
                    "new_final_ms": round(after - 1000 * n["final"], 3)
                    if after is not None
                    else None,
                    "old_onset_ms": round(before - o["onset"], 3),
                    "new_onset_ms": round(after - 1000 * n["onset"], 3)
                    if after is not None
                    else None,
                }
            )
    for name, stats in (("old", first), ("new", second)):
        values = [v[name + "_final_ms"] for v in edits]
        stats["takeover_ms"] = round(median(values), 3) if None not in values else None
    first.update(
        model=orig["model"],
        passed=orig["passed"],
        commands=len(old["commands"]),
        wall_s=round((old["steps"][-1][0] - old["voices"][0]["onset"]) / 1000, 4),
    )
    second.update(
        model=audit["model"],
        passed=audit["success"],
        commands=len(d["actions"]),
        wall_s=round(b[-1][1] - d["audio"][0]["onset"], 4),
    )
    return {
        "key": key,
        "before": first,
        "after": second,
        "edits": edits,
        "archived": old["episode"],
        "source": d["source"],
    }


def compute(docs=DOCS):
    catalog = load(docs / "v05/demos/library.json")
    return {
        "baseline": MAIN,
        "episodes": [compare(docs, key) for key in catalog["available"]],
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--right-arm", type=Path, help="Original two-arm recording")
    cli.add_argument("--output", type=Path, help="New path for right-arm supplement")
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if args.right_arm:
        if not args.output:
            cli.error("Specify a new --output")
        right_arm(args.right_arm, args.output)
    elif args.check:
        demand(compute() == load(OUT / "comparison.json"), "Comparison changed")
    else:
        print(json.dumps(compute(), indent=2, allow_nan=False))
