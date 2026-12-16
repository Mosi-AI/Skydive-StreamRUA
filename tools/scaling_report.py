"""Independently replay and compare all one- or four-GPU camera trials."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import multiprocessing
from pathlib import Path

from streamrua.camera.audit import streams, require
from .camera_report import stats
from .camera_parallel import spans, intersection
from .camera_scaling import ORDERS, ROUTES, TURNS, CHECKS


def record(work):
    from streamrua.camera.score import read, replay

    path, block, variant = work
    d = read(path)
    cfg = d["config"]
    route = variant in ROUTES[0]
    require(
        cfg["early_text"] == (variant == "overlap" or route)
        and cfg["preempt"]
        and cfg["clock"] == "wall"
        and cfg["strategy"] == (variant if route else "planned")
        and cfg["capture"] == "arrival"
        and cfg["parallel_camera"]
        and not cfg["browser"]
        and cfg["seed"] == 0
        and cfg["shuffle"] == 34,
        "Scaling protocol",
    )
    schedule = "probe" if cfg["review_every"] == 42 else "route" if route else "fixed"
    require(
        (schedule == "probe" and cfg["check"] == [405])
        or (cfg["review_every"] == 1200 and cfg["check"] == list(CHECKS)),
        "Review grid",
    )
    jobs, _ = streams(d, strict=True)
    report, states = replay(d, "juice", folder=path)
    es = d["events"]
    requests = [e for e in es if e["event"] == "request"]
    require(
        [(r["step"], r["text"]) for r in requests] == list(TURNS[: len(requests)]),
        "Changed script",
    )
    edits = {r["version"]: r for r in jobs.values() if r["task"] == "plan"}
    controls = d["steps"][1:]
    start = requests[0]["received_ns"]
    starts = [r["begin_ns"] - start for r in controls]
    handovers = []
    for request in requests[1:]:
        version = request["version"]
        origin = request["received_ns"]
        job = edits.get(version)
        step = next((s for s in controls if s["version"] == version), None)

        def stamp(entry, k="ts", origin=origin):
            return entry[k] - origin if entry else None

        first = job["lines"][0] if job and job["lines"] else None
        handovers.append(
            dict(
                version=version,
                received=origin - start,
                dispatch=stamp(job),
                seq=job["seq"] if job else None,
                worker=job["worker"] if job else None,
                image=stamp(job, "prepared_ns"),
                text_start=stamp(job.get("resolve"), "compute_ns") if job else None,
                vision_start=stamp(job.get("vision"), "compute_ns") if job else None,
                line=stamp(first, "received_ns"),
                first=step["step"] if step else None,
                start=stamp(step, "begin_ns"),
                stale=sum(
                    r["version"] < version
                    for r in controls
                    if step and r["step"] >= step["step"]
                ),
            )
        )
    replies = [e for e in es if e["event"] == "check"]
    launched = [r["step"] for r in jobs.values() if r["task"] == "check"]
    missing = sorted(set(cfg["check"]) - set(launched))
    metric, calls = spans(d)
    require(metric == "compute_ns", "Include only generation intervals")
    intervals = [
        dict(entry, begin=entry["begin"] - start, end=entry["end"] - start)
        for entry in calls
    ]
    peak = intersection(intervals)
    hashes = {
        name: sha256((path / name).read_bytes()).hexdigest()
        for name in ["config.json", "events.jsonl", "steps.jsonl", "outcome.json"]
    }
    row = dict(
        block=block,
        variant=variant,
        schedule=schedule,
        gpus=len(cfg["replicas"]),
        edits=handovers,
        peak=len(peak["workers"]),
        starts=starts,
        checks=launched,
        missing=missing,
        v3_steps=sum(r["version"] == 3 for r in controls),
        discards=sum(r["event"] == "discard" for r in es),
        disagreements=[e["step"] for e in replies if not e["agree"]],
        applied_checks=len(replies),
        calls=len(calls),
        intervals=intervals,
        score=report,
        error=d["outcome"].get("error"),
        hashes=hashes,
        last_ten=all(
            s["contacts"]["orange_juice_1"]["in_basket"]
            and s["contacts"]["orange_juice_1"]["on_basket"]
            and s["contacts"]["milk_1"]["on_table"]
            and not any(
                s["contacts"][obj]["any_gripper"]
                for obj in ("orange_juice_1", "milk_1")
            )
            for s in states[-10:]
        ),
    )
    print(
        block,
        variant,
        report["passed"],
        report["actions"],
        missing,
        row["error"],
        flush=True,
    )
    return row


def summarize(rows):
    def ranges(v):
        times = [
            q["start"]
            for r in rows
            for q in r["edits"]
            if q["version"] == v and q["start"] is not None
        ]
        return stats(times)

    final = [e for r in rows for e in r["edits"] if e["version"] == 4]
    return dict(
        attempts=len(rows),
        passed=sum(r["score"]["passed"] for r in rows),
        placed=sum(r["last_ten"] for r in rows),
        missed_marks=sum(bool(r["missing"]) for r in rows),
        first_ms=ranges(2),
        last_ms=ranges(4),
        last_dispatch_ms=stats(
            [e["dispatch"] for e in final if e["dispatch"] is not None]
        ),
        last_line_ms=stats([e["line"] for e in final if e["start"] is not None]),
        last_gate_ms=stats(
            [e["start"] - e["line"] for e in final if e["start"] is not None]
        ),
        early=sum(
            e["text_start"] < e["image"] for e in final if e["text_start"] is not None
        ),
        started_third=sum(
            e["text_start"] is not None
            for r in rows
            for e in r["edits"]
            if e["version"] == 3
        ),
        steps=sum(r["score"]["actions"] for r in rows),
        frames=sum(r["score"]["rgb_checked"] for r in rows),
        intervals_ms=stats(
            [b - a for r in rows for a, b in zip(r["starts"], r["starts"][1:])]
        ),
        over_100ms=sum(
            b - a > 100000000
            for r in rows
            for a, b in zip(r["starts"], r["starts"][1:])
        ),
        obsolete=sum(r["v3_steps"] for r in rows),
        conflicts=sum(len(r["disagreements"]) for r in rows),
        peak_calls=max(r["peak"] for r in rows),
    )


def audit(data):
    rows = data["rows"]
    meta = data["workers"]
    require(data["schedule"] in ("probe", "fixed", "route"), "Study schedule")
    orders = ROUTES if data["schedule"] == "route" else ORDERS
    require(
        len(meta) in (1, 4)
        and len({m["cuda_index"] for m in meta}) == len(meta)
        and all(
            m["model"] == "Fast-RUA-9B-SFT"
            and m["device"] == "cuda"
            and m["dtype"] == "torch.bfloat16"
            and m["weights_sha256"]
            == "ef90734af6fdb8da482c58e4e73fd98b6af5520a39dd819f73f6836af384d1db"
            and m["engine"] == "stream"
            and m["warm_requests"]
            and "4090" in m["gpu"]
            for m in meta
        ),
        "Resident GPUs",
    )
    require(
        [(r["block"], r["variant"]) for r in rows]
        == [(i, v) for i, order in enumerate(orders, 1) for v in order],
        "Counterbalanced order",
    )
    require(
        len(set(r["hashes"]["events.jsonl"] for r in rows)) == len(rows),
        "Duplicated run",
    )
    for r in rows:
        s = r["score"]
        require(
            r["gpus"] == len(meta)
            and 1 <= r["peak"] <= len(meta)
            and r["schedule"] == data["schedule"]
            and s["clock"] == "wall"
            and s["expected"] == "juice",
            "Active workers",
        )
        require(
            len(r["starts"]) == s["actions"] == s["rgb_checked"] - 1
            and all(a < b for a, b in zip(r["starts"], r["starts"][1:])),
            "Camera timestamps",
        )
        calls = r["intervals"]
        require(
            r["calls"] == len(calls)
            and all(
                0 <= c["begin"] < c["end"]
                and 0 <= c["worker"] < len(meta)
                and c["kind"] in ("resolve", "vision", "plan", "motion")
                and 1 <= c["version"] <= 4
                for c in calls
            )
            and len(intersection(calls)["workers"]) == r["peak"],
            "Parallel generation intervals",
        )
        require(
            len({(c["seq"], c["kind"]) for c in calls}) == len(calls), "Repeated stage"
        )
        require(
            [e["version"] for e in r["edits"]] == [2, 3, 4][: len(r["edits"])]
            and (len(r["edits"]) == 3 or not s["passed"]),
            "Edit order",
        )
        require(
            not r["v3_steps"] and 3 not in s["versions"],
            "Intermediate version controlled the arm",
        )
        require(r["checks"] == sorted(set(r["checks"])), "Duplicated checks")
        expected = CHECKS if data["schedule"] != "probe" else (405,)
        plans = [c for c in calls if c["kind"] == "plan"]
        if r["variant"] == "resolved":
            require(not plans, "Unexpected planning call")
        elif s["passed"]:
            require(
                {1, 2, 4} <= {c["version"] for c in plans},
                "Missing transfer generation",
            )
        require(
            r["missing"] == sorted(set(expected) - set(r["checks"]))
            and (r["schedule"] == "probe" or set(r["checks"]) <= set(CHECKS)),
            "Unreported review marks",
        )
        versions = [
            (e["version"], e["first"]) for e in r["edits"] if e["first"] is not None
        ]
        require(
            versions == list(zip(s["versions"][1:], s["first_steps"][1:], strict=True)),
            "Switch count",
        )
        for e in r["edits"]:
            require(not e["stale"], "Stale control")
            for source, phase in (
                ("text_start", "resolve"),
                ("vision_start", "vision"),
            ):
                group = [
                    c for c in calls if c["seq"] == e["seq"] and c["kind"] == phase
                ]
                require(
                    [c["begin"] - e["received"] for c in group]
                    == ([] if e[source] is None else [e[source]])
                    and all(
                        c["version"] == e["version"] and c["worker"] == e["worker"]
                        for c in group
                    ),
                    "Edit timestamps or worker",
                )
            if e["text_start"] is not None:
                require(
                    e["text_start"] >= e["dispatch"] >= 0
                    and (r["variant"] != "image" or e["text_start"] >= e["image"]),
                    "Resolution order",
                )
            if e["vision_start"] is not None:
                require(
                    e["vision_start"] >= e["image"]
                    and e["text_start"] >= e["dispatch"],
                    "Image or text order",
                )
            if e["start"] is not None:
                require(
                    e["start"] == r["starts"][e["first"] - 13] - e["received"]
                    and e["start"] >= e["line"] >= e["vision_start"],
                    "Handover timestamp",
                )
        if r["error"]:
            require(
                not s["execution_complete"] and not s["passed"],
                "Failure was not counted",
            )
        if s["passed"]:
            require(s["versions"] == [1, 2, 4], "Successful handovers")
            require(
                not r["missing"]
                and s["execution_complete"]
                and r["last_ten"]
                and s["objects"]["milk_1"]["displacement_mm"] <= 15,
                "Successful placement",
            )
    summaries = {
        k: summarize([r for r in rows if r["variant"] == k]) for k in orders[0]
    }
    require(data.get("summary", summaries) == summaries, "Aggregate mismatch")
    return summaries


def collect(root, workers):
    tasks = []
    order = json.loads((root / "order.json").read_text())
    require(
        order in (list(map(list, ORDERS)), list(map(list, ROUTES))),
        "Six pairs required",
    )
    for i, block in enumerate(order, 1):
        for variant in block:
            (case,) = (root / f"{i:02d}-{variant}").glob("*-camera-*")
            tasks.append((case, i, variant))
    with ProcessPoolExecutor(
        workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        rows = list(pool.map(record, tasks))
    result = dict(
        workers=json.loads((root / "ready.json").read_text()),
        rows=rows,
        schedule=rows[0]["schedule"],
    )
    result["summary"] = audit(result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--workers", type=int, choices=range(1, 7), default=2)
    q = p.parse_args()
    if q.output:
        data = collect(q.path, q.workers)
        with q.output.open("x") as out:
            print(json.dumps(data, separators=(",", ":")), file=out)
    else:
        data = json.loads(q.path.read_text())
    print(json.dumps(audit(data), indent=2))


if __name__ == "__main__":
    main()
