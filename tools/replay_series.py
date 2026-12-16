"""Check a four-mode campaign by rerunning each physical step and camera frame.

Use the simulator interpreter for --replay. The other commands use only
Python's standard library. Parts can finish in any order. Nothing is ever
overwritten and a task failure remains a failure after successful replay.
"""

from __future__ import annotations
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.check_pairs import FIRST, require, schedule

DATA = ROOT / "docs/data"


def fingerprint(d):
    return {
        name: hashlib.sha256((d / name).read_bytes()).hexdigest()
        for name in ("trials.csv", "intervals.json.gz")
    }


def report(payload, d=DATA):
    require(
        payload["campaign"] == fingerprint(d), "Replay refers to a different campaign"
    )
    with (d / "trials.csv").open(newline="", encoding="utf8") as handle:
        trials = list(csv.DictReader(handle))
    runs = json.loads(gzip.decompress((d / "intervals.json.gz").read_bytes()))["runs"]
    rows = payload["episodes"]
    ordered = list(schedule())
    require(
        [t["run"] for t in trials] == ordered == [r["run"] for r in rows]
        and set(ordered) == set(runs),
        "Replay coverage or order",
    )
    count = dict(
        episodes=len(rows),
        steps=0,
        rendered=0,
        controls=0,
        model_calls=0,
        distinct_input_steps=0,
    )
    failed = []
    for t, r in zip(trials, rows, strict=True):
        name = t["run"]
        steps = int(t["steps"])
        controls = steps - FIRST + 1
        require(
            controls > 0 and controls == len(runs[name]["controls"]),
            name + " control count",
        )
        require(
            r["verified"] is True
            and not r["errors"]
            and r["case_pass"] is (t["success"] == "True")
            and r["failures"] == [m for m in t["errors"].split(",") if m]
            and r["case_pass"] is (not r["failures"]),
            name + " task outcome",
        )
        require(
            r["replay"]
            == dict(steps=steps, rendered=steps + 1, recomputed_controls=controls),
            name + " partial replay",
        )
        video = r["videos"]
        require(
            video["raw"] == steps + 1
            and video["realtime"] == controls
            and 0 <= video["max_pts_error_ms"] <= 0.5,
            name + " frame clock",
        )
        calls = int(t["model_calls"])
        distinct = r["inference_frames"]
        require(
            len(set(item[2] for item in runs[name]["returns"])) <= distinct <= calls,
            name + " input frame count",
        )
        count["steps"] += steps
        count["rendered"] += steps + 1
        count["controls"] += controls
        count["model_calls"] += calls
        count["distinct_input_steps"] += distinct
        if not r["case_pass"]:
            failed.append(name)
    return dict(**count, task_failures=failed)


def merge(parts, d=DATA):
    items = {}
    for path in parts:
        with path.open(encoding="utf8") as f:
            for line in f:
                if not line.lstrip().startswith("{"):
                    continue
                record = json.loads(line)
                name = record["run"]
                require(name not in items, "Duplicate episode " + name)
                items[name] = record
    names = list(schedule())
    require(set(names) == set(items), "Missing or unexpected replays")
    result = dict(campaign=fingerprint(d), episodes=[items[k] for k in names])
    report(result, d)
    return result


def reexecute(path, start, end, output):
    from streamrua.replay import verify

    with output.open("x", encoding="utf8", buffering=1) as f:
        for name in schedule():
            if start <= int(name[:2]) <= end:
                print(name, flush=True)
                row = verify(path / name, physics=True, full=True)
                print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=f)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--replay", type=Path, help="Original comparison directory")
    mode.add_argument("--merge", type=Path, nargs="+", help="Completed JSONL parts")
    mode.add_argument("--verify", type=Path, help="Saved portable report")
    ap.add_argument("--first", type=int, default=1)
    ap.add_argument("--last", type=int, default=20)
    ap.add_argument("--output", type=Path)
    ap.add_argument(
        "--data",
        type=Path,
        default=DATA,
        help="Directory containing trials.csv and intervals.json.gz from run.sh report",
    )
    args = ap.parse_args()
    if args.verify:
        result = json.loads(args.verify.read_text(encoding="utf8"))
    else:
        if not args.output:
            ap.error("--output is required when writing a new run")
        if args.replay:
            if not (1 <= args.first <= args.last <= 20):
                ap.error("Expected rounds between 1 and 20")
            reexecute(args.replay, args.first, args.last, args.output)
            return
        result = merge(args.merge, args.data)
        with args.output.open("x", encoding="utf8") as f:
            print(json.dumps(result, allow_nan=False, separators=(",", ":")), file=f)
    print(json.dumps(report(result, args.data), indent=2))


if __name__ == "__main__":
    main()
