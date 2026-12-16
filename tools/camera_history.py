"""Audit fresh-vs-repeated text prefills on live four-replica camera replays.

Renders every frame again when given a local batch. A public, compact JSON
can be checked without weights, torch, images or simulator state. Comparisons
use the same input IDs from the four recorded baseline dialogues.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import multiprocessing
from pathlib import Path
from statistics import median

from streamrua.camera.audit import load_public, require, streams
from .camera_lookup import DIALOGUES


def digest(x):
    return sha256(
        json.dumps(x, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def fields(job):
    a = job["resolve"]
    c = a["cache"]
    return dict(
        seq=job["seq"],
        version=job["version"],
        worker=job["worker"],
        step=job["step"],
        input_sha256=digest(a["input_ids"]),
        tokens=len(a["input_ids"]),
        ids=a["ids"],
        repeat=c.get("dialogue_reused", 0),
        reused=c["reused_tokens"],
        first_ns=a["token_ns"][0] - a["start_ns"],
        total_ns=a["end_ns"] - a["start_ns"],
        rgb=job["rgb"],
        vision=job["vision"]["text"] if job["vision"] else None,
        issued=bool(job.get("motion")),
    )


def replay_one(item):
    from streamrua.camera.score import read, replay
    from tools.check_camera import verify_dialogue

    path, code = item
    d = read(path)
    d["code"] = code
    cfg = d["config"]
    require(
        not cfg.get("browser") and not cfg["voice"] and cfg["strategy"] == "resolved",
        "Scripted dialogue only",
    )
    jobs, commits = streams(d, strict=True)
    verify_dialogue(d, jobs, commits)
    ref = load_public(code)
    report, _ = replay(d, ref["summary"]["expected"], folder=path)
    require(report["passed"], "Incomplete trial. Keep all raw runs.")
    calls = []
    for j in jobs.values():
        if j.get("vision"):
            require(not j["vision"].get("cache"), "Image prefill must be fresh")
        if not j.get("resolve"):
            continue
        a = j["resolve"]
        require(a["backend"] == "cuda_graph" and not a["fallback"], "Text decoder")
        calls.append(fields(j))
    return dict(
        case=code,
        calls=calls,
        workers=cfg["replicas"],
        score=report,
        hashes={
            k: sha256((path / k).read_bytes()).hexdigest()
            for k in ("events.jsonl", "steps.jsonl", "config.json", "outcome.json")
        },
    )


def compare(data):
    rows = data["rows"]
    require([r["case"] for r in rows] == list(DIALOGUES), "Dialogue order")
    require(
        len({r["hashes"]["events.jsonl"] for r in rows}) == len(rows), "Duplicate trial"
    )
    repeated = []
    fresh = []
    visual = 0
    reference = data.get("reference")
    if reference is not None:
        require([r["case"] for r in reference] == list(DIALOGUES), "Reference order")
    for index, row in enumerate(rows):
        d = load_public(row["case"])
        jobs, _ = streams(d, strict=True)
        base = [fields(j) for j in jobs.values() if j.get("resolve")]
        reference_workers = d["config"]["replicas"]
        if reference is not None:
            other = reference[index]
            require(
                other["score"]["passed"]
                and other["score"]["expected"] == d["summary"]["expected"]
                and other["score"]["actions"] + 1 == other["score"]["rgb_checked"]
                and other["hashes"]["events.jsonl"] != row["hashes"]["events.jsonl"],
                "Independent reference",
            )
            for r, b in zip(other["calls"], base, strict=True):
                require(
                    all(
                        r[k] == b[k]
                        for k in (
                            "seq",
                            "version",
                            "worker",
                            "step",
                            "input_sha256",
                            "tokens",
                            "ids",
                            "vision",
                            "issued",
                        )
                    )
                    and r["repeat"] == 0
                    and r["reused"] == b["reused"]
                    and 0 < r["first_ns"] <= r["total_ns"],
                    "Changed baseline request",
                )
            reference_workers = other["workers"]
            base = other["calls"]
        meta = row["workers"]
        require(
            len(row["calls"]) == len(base)
            and len(meta) == 4
            and len({w["cuda_index"] for w in meta}) == 4,
            "Incomplete batch",
        )
        for a, b in zip(meta, reference_workers, strict=True):
            require(
                a["engine"] == "history"
                and b["engine"] == "stream"
                and a["weights_sha256"] == d["config"]["replicas"][0]["weights_sha256"]
                and (reference is None or a["cuda_index"] == b["cuda_index"])
                and all(
                    a[k] == b[k]
                    for k in (
                        "weights_sha256",
                        "dtype",
                        "gpu",
                        "model",
                        "role",
                    )
                ),
                "Worker or hardware changed",
            )
        score = row["score"]
        require(
            score["passed"]
            and score["expected"] == d["summary"]["expected"]
            and score["actions"] + 1 == score["rgb_checked"]
            and score["versions"] == [1, 2, 4],
            "Replay or owner",
        )
        last = {}
        for a, b in zip(row["calls"], base, strict=True):
            require(
                all(
                    a[k] == b[k]
                    for k in (
                        "seq",
                        "version",
                        "worker",
                        "step",
                        "input_sha256",
                        "tokens",
                        "ids",
                        "vision",
                        "issued",
                    )
                ),
                "Different dialogue or decision",
            )
            require(
                0 < a["first_ns"] <= a["total_ns"] and a["tokens"] >= 64, "Call clock"
            )
            prev = last.get(a["worker"])
            hit = (
                prev
                and prev["version"] == a["version"]
                and prev["input_sha256"] == a["input_sha256"]
            )
            require(
                a["repeat"] == (a["tokens"] if hit else 0)
                and a["reused"] == (a["tokens"] if hit else b["reused"]),
                "Invalid reuse boundary",
            )
            if hit:
                repeated.append((a, b))
                require(a["rgb"] != prev["rgb"], "Stale frame")
                if a["vision"]:
                    visual += 1
            else:
                fresh.append((a, b))
            last[a["worker"]] = a
    result = dict(
        replays=len(rows),
        fresh=len(fresh),
        hits=len(repeated),
        new_images_read=visual,
        dialogue_tokens=sum(a["repeat"] for a, _ in repeated),
    )
    for i, mode in enumerate(("history", "stream")):
        result[mode] = {
            k.replace("_ns", "_ms"): round(
                median(pair[i][k] for pair in repeated) / 1e6, 3
            )
            for k in ("first_ns", "total_ns")
        }
    return result


def audit(data):
    actual = compare(data)
    require(actual == data["summary"], "Dialogue prefill report")
    return actual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input", type=Path, help="A report, or a camera-dialogue --engine history run"
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--reference",
        type=Path,
        help="Local matched camera-dialogue --engine stream batch",
    )
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    args = parser.parse_args()
    if args.reference and not args.output:
        parser.error("--reference requires --output")
    if args.output:

        def tasks(root):
            for i, code in enumerate(DIALOGUES, 1):
                (path,) = (root / str(i)).glob("*-camera-*")
                yield (path, code)

        with ProcessPoolExecutor(
            args.workers, mp_context=multiprocessing.get_context("spawn")
        ) as executor:
            data = dict(rows=list(executor.map(replay_one, tasks(args.input))))
            if args.reference:
                data["reference"] = list(
                    executor.map(replay_one, tasks(args.reference))
                )
        data["summary"] = compare(data)
        with args.output.open("x", encoding="utf-8") as out:
            print(json.dumps(data, ensure_ascii=False, separators=(",", ":")), file=out)
    else:
        data = json.loads(args.input.read_text())
    print(audit(data))


if __name__ == "__main__":
    main()
