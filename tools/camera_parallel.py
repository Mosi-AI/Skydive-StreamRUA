"""Reconstruct overlap from independent worker clocks and ordered control steps.

These are host intervals around calls on separate GPUs. They do not estimate
accelerator utilization or prove which individual CUDA kernels were active.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import json
from collections import Counter

from streamrua.camera.audit import load_public, require, streams

DATA = Path(__file__).resolve().parents[1] / "docs/data/camera"
MULTI = ("relay", "parallel", "burst")
BASE = [
    "把橙汁放进篮子里。",
    "换成牛奶。",
    "先把手里的放回原处。",
    "还是把最开始要的那盒放进篮子里。",
]


def spans(d):
    events = [
        x
        for x in d["events"]
        if x["event"] == "reply"
        and x["kind"] in ("vision", "motion", "resolve", "plan")
    ]
    metric = "compute_ns" if all("compute_ns" in x for x in events) else "start_ns"
    calls = []
    for e in events:
        a = e[metric]
        b = e["end_ns"]
        require(
            e["start_ns"]
            <= a
            <= e["token_ns"][0]
            <= e["token_ns"][-1]
            <= b
            <= e["received_ns"],
            "Model call timestamps",
        )
        require(
            e["backend"] == "cuda_graph" and e["fallback"] is None,
            "Expected CUDA graph",
        )
        calls.append(
            dict(
                begin=a,
                end=b,
                worker=e["worker"],
                seq=e["seq"],
                version=e["version"],
                kind=e["kind"],
            )
        )
    calls.sort(key=lambda x: x["begin"])
    return metric, calls


def intersection(items):
    """Half-open intervals. A single process cannot account for two lanes."""
    peak = duration = 0
    best = None
    for c in items:
        start = c["begin"]
        group = [x for x in items if x["begin"] <= start < x["end"]]
        require(
            group and len({x["worker"] for x in group}) == len(group),
            "Overlapping calls on one worker",
        )
        end = min(x["end"] for x in group)
        if (len(group), end - start) > (peak, duration):
            peak, duration = len(group), end - start
            best = dict(
                start=start, end=end, workers=sorted(group, key=lambda r: r["worker"])
            )
    require(best is not None, "No observed call interval")
    return best


def summarize(data):
    code = data["code"]
    require(code in MULTI, "Unknown multi-GPU recording")
    cfg = data["config"]
    jobs, changes = streams(data, strict=True)
    models = cfg["replicas"]
    cards = [m.get("cuda_index") for m in models]
    # For the first mixed recording the launcher kept a separate mapping
    # captured from the four child processes before inference started.
    if code == "parallel":
        report = json.loads((DATA / "parallel/cards.json").read_text())
        for card, m in zip(report["workers"], models, strict=True):
            require(
                m["model"] == "Fast-RUA-" + card["model"].upper() + "-SFT"
                and card["role"] == m["role"],
                "Assignment differs from model identity",
            )
        cards = [c["index"] for c in report["workers"]]
    require(
        cards == [4, 5, 6, 7]
        and all(
            m["device"] == "cuda"
            and m["engine"] == "stream"
            and m["warm_requests"] > 0
            and m["dtype"] == "torch.bfloat16"
            for m in models
        ),
        "Expected four independently warmed GPUs",
    )
    roles = [m["role"] for m in models]
    split = code == "parallel"
    require(
        roles
        == (
            ["decide", "act", "check", "decide"]
            if split
            else ["check", "check", "full", "full"]
        ),
        "Worker layout",
    )
    require(
        [m["model"] for m in models]
        == [
            "Fast-RUA-" + ("4B" if split and i == 1 else "9B") + "-SFT"
            for i in range(4)
        ],
        "Checkpoint routing",
    )
    require(
        cfg["clock"] == "wall"
        and cfg["parallel_camera"]
        and cfg["capture"] == "arrival",
        "Capture mode",
    )
    suite = {
        "burst": ([12, 146, 149], [1, 3], ["G A", "D A", "G G"], [2, 2, 3]),
        "relay": (
            [12, 146, 406, 409],
            [1, 2, 4],
            ["G A", "D A", "D D", "G A"],
            [2, 2, 2, 3],
        ),
        "parallel": (
            [12, 146, 406, 416],
            [1, 2, 4],
            ["G A", "D A", "D D", "G A"],
            [0, 0, 0, 3],
        ),
    }
    when, owners, answers, lanes = suite[code]
    turns = [r for r in data["events"] if r["event"] == "request"]
    edits = [q for q in jobs.values() if q["task"] == "plan"]
    require(
        [t["text"] for t in turns] == BASE[: len(when)]
        and [t["step"] for t in turns] == when
        and [q["step"] for q in edits] == when
        and [q["worker"] for q in edits] == lanes
        and [q["vision"]["text"] for q in edits] == answers,
        "Changed dialogue or visual reply",
    )
    require(
        [e["version"] for e in changes.values()] == owners
        and all(e["stream_open"] for e in changes.values()),
        "Expected streaming takeover",
    )
    require(
        all(
            q["task"] == "plan" or roles[q["worker"]] == "check" for q in jobs.values()
        ),
        "Unexpected review worker",
    )
    for q in edits:
        if q["motion"]:
            require(
                q["motion"]["worker"] == (1 if split else q["worker"]),
                "Motion generation role",
            )
    checks = [e for e in data["events"] if e["event"] == "check"]
    missed = [q["step"] for q in checks if not q["agree"]]
    require(
        missed == ([243, 257] if split else [])
        and len(checks) == dict(parallel=55, relay=17, burst=6)[code],
        "Missing or different review",
    )
    metric, calls = spans(data)
    observed = Counter(c["worker"] for c in calls)
    require(set(observed) == set(range(4)), "Unused worker")
    peak = intersection(calls)
    peak_ns = peak["end"] - peak["start"]
    require(
        len(peak["workers"]) == dict(relay=4, burst=3, parallel=2)[code],
        "Concurrent worker count",
    )
    within = [r for r in data["steps"] if peak["start"] <= r["begin_ns"] < peak["end"]]
    require(within, "No control step during peak")
    if code == "relay":
        require(
            metric == "compute_ns"
            and [r["step"] for r in within] == [413]
            and 53_670_000 < peak_ns < 53_690_000
            and [q["kind"] for q in peak["workers"]]
            == ["vision", "vision", "vision", "resolve"]
            and [q["version"] for q in peak["workers"]] == [2, 2, 3, 4]
            and within[0]["version"] == 2,
            "Four-way overlap",
        )
        require(
            cfg["early_text"]
            and edits[-1]["resolve"]["compute_ns"] < edits[-1]["prepared_ns"]
            and edits[-1]["vision"]["start_ns"] >= edits[-1]["prepared_ns"],
            "Text/image overlap",
        )
    else:
        require(metric == "start_ns", "Original request clock")
    stage = [t["received_ns"] for t in turns]
    track = {c["version"]: n for n, c in changes.items()}
    shifts = []
    for e in edits[1:]:
        v = e["version"]
        received = stage[v - 1]
        n = track.get(v)
        first = next((r for r in data["steps"] if r["step"] == n), None)
        require(n is None or first["version"] == v, "Version change")
        shifts.append(
            dict(
                version=v,
                source=e["step"],
                dispatch_ns=e["ts"] - received,
                first=n,
                latency_ns=first["begin_ns"] - received if first else None,
                steps=sum(s["version"] == v for s in data["steps"]),
            )
        )
    return dict(
        cards=cards,
        metric=metric,
        per_worker=[observed[i] for i in range(4)],
        peak=peak,
        peak_ns=peak_ns,
        frame=within[len(within) // 2]["step"],
        checks=len(checks),
        conflicts=missed,
        edits=shifts,
    )


def audit():
    return {code: summarize(load_public(code)) for code in MULTI}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path)
    q = p.parse_args()
    d = audit()
    if q.output:
        with q.output.open("x", encoding="utf8") as f:
            print(json.dumps(d, indent=2), file=f)
    for k, v in d.items():
        print(
            k,
            v["per_worker"],
            round(v["peak_ns"] / 1e6, 3),
            "ms at",
            v["frame"],
            v["edits"][-1],
        )


if __name__ == "__main__":
    main()
