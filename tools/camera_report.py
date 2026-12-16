"""Replay all attempts in a camera-series study and report monotonic timings.

The released JSON contains the per-step offsets from request two, including
failed trials. No camera, simulator, checkpoint or GPU is needed to re-tabulate
it. Re-creating that file requires the complete local run directories.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import math
import multiprocessing
from pathlib import Path

from streamrua.camera.audit import SETTLE, require, streams
from .camera_series import BLOCKS, VARIANTS


def stats(ns):
    a = sorted(ns)

    def rank(x):
        return round(a[math.ceil(len(a) * x) - 1] / 1e6, 3) if a else None

    return dict(n=len(a), p50=rank(0.5), p95=rank(0.95), maximum=rank(1))


def timing(d):
    jobs, commits = streams(d, strict=True)
    events = d["events"]
    controls = d["steps"][1:]
    requests = [e for e in events if e["event"] == "request"]
    require(
        len(requests) == 2 and requests[1]["step"] == 146,
        "Expected one carrying revision",
    )
    origin = requests[1]["received_ns"]
    starts = [s["begin_ns"] - origin for s in controls]
    old = [s for s in controls if s["version"] == 1 and s["begin_ns"] >= origin]
    stale = sum(
        s["version"] != 2
        for s in controls
        if s["step"] >= max(commits) and len(commits) == 2
    )
    checks = [e for e in events if e["event"] == "check"]
    replies = [e for e in events if e["event"] == "reply" and e.get("backend")]
    record = dict(
        starts_ns=starts,
        first_steps=list(commits),
        old_steps=len(old),
        stale=stale,
        checks=len(checks),
        agreements=sum(c["agree"] for c in checks),
        disagreements=[
            dict(step=c["step"], answer=c["goal"], expected=c["expected"])
            for c in checks
            if not c["agree"]
        ],
        discards=sum(e["event"] == "discard" for e in events),
        generated=len(replies),
        cuda_graph=sum(e["backend"] == "cuda_graph" for e in replies),
        cache_reuse=sum((e["cache"] or {}).get("reused_tokens", 0) for e in replies),
        initial_ns=controls[0]["begin_ns"] - requests[0]["received_ns"],
        revision=None,
    )
    if len(commits) != 2:
        return record
    first, commit = list(commits.items())[1]
    j = jobs[commit["seq"]]
    arrival = j["lines"][0]
    start = starts[first - SETTLE - 1]
    record["revision"] = dict(
        frame=j["step"],
        worker_step=j.get("worker_step", j["step"]),
        image=j["rgb"],
        read=j["vision"]["text"],
        hand=j["hand"],
        first=arrival["line"],
        resolve=j.get("resolve", {}).get("text"),
        plan=j.get("plan", {}).get("text"),
        stream_open=commit["stream_open"],
        dispatch_ns=j["ts"] - origin,
        prepared_ns=j["prepared_ns"] - origin,
        visual_ns=j["vision"]["end_ns"] - origin,
        decoded_ns=arrival["decoded_ns"] - origin,
        received_ns=arrival["received_ns"] - origin,
        commit_ns=commit["ts"] - origin,
        start_ns=start,
        done_ns=j["motion"]["end_ns"] - origin,
    )
    return record


def trial(arg):
    label, folder, block, position = arg
    from streamrua.camera.score import read, replay

    d = read(folder)
    cfg = d["config"]
    require(
        (cfg["strategy"], cfg["capture"]) == VARIANTS[label]
        and not cfg["browser"]
        and not cfg["voice"]
        and cfg["clock"] == "wall"
        and cfg["review_every"] == 36
        and cfg["parallel_camera"]
        and cfg["seed"] == 0
        and cfg["shuffle"] == 34,
        "Unexpected rollout",
    )
    require(
        cfg["replicas"] == json.loads((folder.parents[1] / "ready.json").read_text()),
        "Worker changed",
    )
    requests = [e["text"] for e in d["events"] if e["event"] == "request"]
    require(requests == ["把橙汁放进篮子里。", "换成牛奶。"], "Different messages")
    record = timing(d)
    summary, states = replay(d, "milk", folder=folder)
    held = states[146 - SETTLE]["contacts"]["orange_juice_1"]["grasp"]
    require(held, "Correction did not occur while holding orange juice")
    passed = summary["passed"]
    print(
        block,
        label,
        len(states),
        "PASS" if passed else "FAIL",
        record["first_steps"],
        flush=True,
    )
    return dict(
        block=block,
        position=position,
        variant=label,
        held=held,
        score=summary,
        events_sha256=sha256((folder / "events.jsonl").read_bytes()).hexdigest(),
        **record,
    )


def aggregate(labels):
    rows = [s["revision"] for s in labels if s["revision"]]
    intervals = [
        b - a for s in labels for a, b in zip(s["starts_ns"], s["starts_ns"][1:])
    ]
    windows = []
    for s in labels:
        if s["revision"]:
            i = s["first_steps"][-1] - SETTLE - 1
            a = s["starts_ns"][146 - SETTLE - 1 : i + 6]
            windows.extend(y - x for x, y in zip(a, a[1:]))
    return dict(
        attempts=len(labels),
        passed=sum(s["score"]["passed"] for s in labels),
        commits=len(rows),
        stale=sum(s["stale"] for s in labels),
        overlaps=sum(r["start_ns"] < r["done_ns"] for r in rows),
        steps=sum(s["score"]["actions"] for s in labels),
        checked_frames=sum(s["score"]["rgb_checked"] for s in labels),
        checks=sum(s["checks"] for s in labels),
        agreements=sum(s["agreements"] for s in labels),
        discard=sum(s["discards"] for s in labels),
        first_ms=stats([s["initial_ns"] for s in labels]),
        image_ms=stats([r["prepared_ns"] for r in rows]),
        visual_ms=stats([r["visual_ns"] for r in rows]),
        decoded_ms=stats([r["decoded_ns"] for r in rows]),
        commit_ms=stats([r["commit_ns"] for r in rows]),
        start_ms=stats([r["start_ns"] for r in rows]),
        ready_to_step_ms=stats([r["start_ns"] - r["received_ns"] for r in rows]),
        interval_ms=stats(intervals),
        window_ms=stats(windows),
        over_100_ms=sum(i > 100_000_000 for i in intervals),
    )


def audit(data):
    order = data["order"]
    if order and "preempt" in order[0]:
        from .camera_interrupt import audit as interruption_audit

        return interruption_audit(data)
    require(
        1 <= len(order) <= 6 and order == [list(b) for b in BLOCKS[: len(order)]],
        "Trial order",
    )
    (worker,) = data["worker"]
    require(
        worker["model"] == "Fast-RUA-9B-SFT"
        and worker["engine"] == "stream"
        and worker["device"] == "cuda"
        and worker["warm_requests"] == 6,
        "Worker",
    )
    trials = data["trials"]
    require(len(trials) == len(order) * 3, "Trial count")
    for i, t in enumerate(trials):
        block, pos = divmod(i, 3)
        require(
            t["block"] == block + 1
            and t["position"] == pos + 1
            and t["variant"] == order[block][pos],
            "Trial ID",
        )
        report = t["score"]
        a = t["starts_ns"]
        require(
            len(a) == report["actions"] == report["rgb_checked"] - 1
            and a[146 - SETTLE - 1] < 0 <= a[146 - SETTLE]
            and all(x < y for x, y in zip(a, a[1:])),
            "Step time series",
        )
        require(
            report["clock"] == "wall"
            and report["expected"] == "milk"
            and report["first_steps"] == t["first_steps"]
            and t["held"]
            and not t["stale"],
            "Control source",
        )
        require(t["checks"] == len(t["disagreements"]) + t["agreements"], "Check count")
        if report["passed"]:
            milk = report["objects"]["milk_1"]
            juice = report["objects"]["orange_juice_1"]
            require(
                report["execution_complete"]
                and milk["in_basket"]
                and milk["supported"]
                and milk["grasp_steps"]
                and milk["released"]
                and juice["released"]
                and juice["on_table"]
                and juice["displacement_mm"] <= 15,
                "Score",
            )
        r = t["revision"]
        if r is None:
            require(
                not report["passed"] and len(t["first_steps"]) == 1, "Missing revision"
            )
            continue
        step = t["first_steps"][1]
        require(
            r["start_ns"] == a[step - SETTLE - 1]
            and t["old_steps"] == step - 147
            and 146 <= r["frame"] <= r["worker_step"] < step,
            "Handover step",
        )
        require(
            0
            <= max(r["prepared_ns"], r["dispatch_ns"])
            <= r["visual_ns"]
            <= r["decoded_ns"]
            <= r["received_ns"]
            <= r["commit_ns"]
            <= r["start_ns"]
            and r["decoded_ns"] <= r["done_ns"],
            "Revision clock",
        )
        require(
            bool(r["resolve"]) == bool(r["plan"]) == (t["variant"] == "planned"),
            "Inference strategy",
        )
        require(
            r["frame"] == (r["worker_step"] if t["variant"] == "deferred" else 146),
            "Exposure timing",
        )
    result = {k: aggregate([r for r in trials if r["variant"] == k]) for k in VARIANTS}
    require(result == data["summary"], "Aggregate mismatch")
    return result


def collect(root, workers):
    order = json.loads((root / "order.json").read_text())
    inspect, combine = trial, aggregate
    if "preempt" in order[0]:
        from .camera_interrupt import trial as inspect, aggregate as combine
    tasks = []
    for i, block in enumerate(order, 1):
        for j, key in enumerate(block, 1):
            (folder,) = (root / f"{i:02d}-{key}").glob("*-camera-*")
            tasks.append((key, folder, i, j))
    if workers == 1:
        rows = list(map(inspect, tasks))
    else:
        with ProcessPoolExecutor(
            workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            rows = list(pool.map(inspect, tasks))
    result = dict(
        order=order,
        worker=json.loads((root / "ready.json").read_text()),
        trials=rows,
        summary={k: combine([r for r in rows if r["variant"] == k]) for k in order[0]},
    )
    audit(result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument(
        "--output",
        type=Path,
        help="New report to create from the unmodified batch directory",
    )
    p.add_argument("--workers", type=int, choices=range(1, 7), default=1)
    q = p.parse_args()
    if q.output:
        data = collect(q.root, q.workers)
        with q.output.open("x", encoding="utf8") as f:
            print(json.dumps(data, ensure_ascii=False, separators=(",", ":")), file=f)
    else:
        data = json.loads(q.root.read_text())
    print(json.dumps(audit(data), indent=2))


if __name__ == "__main__":
    main()
