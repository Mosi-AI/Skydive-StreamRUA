"""Small, portable simulation traces. No GPU, network or model weights on playback."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from streamrua.audit import (
    FIRST,
    check_case,
    evaluate,
    ownership,
    physical_outcome,
    records,
    stalls,
    timeline,
)
from streamrua.evidence import encode, save
from streamrua.physics import CARTONS, TASK
from streamrua.replay import reexecute, require
from streamrua.scenarios import LONG_TAKES, stimuli

LABELS = [f"D{i:02}" for i in range(1, 11)] + [
    "D01-late",
    "straight",
    "cut",
    "D10-serial-1",
    "D10-event-1",
    "D10-stream-1",
]
REPLAYS = LABELS + list(LONG_TAKES)
EVENTS = set(
    """reset ready trigger command queued assigned forward_started worker_return
receipt handover phase review coalesced discard cameras_closed closed dropped_before_forward
arm_call arm_end offer voice_start voice_partial voice_end voice_final injection_begin injection_end""".split()
)
TRACE_DIR = ROOT / "docs/data/traces"


def relative(record, origin):
    return {
        key: (value - origin if key.endswith("_ns") and value is not None else value)
        for key, value in record.items()
        if key not in ("utterance", "display_ns", "backlog", "scene_ns")
    }


def collect(path, label):
    """Only scripted, audited inputs are eligible for the public bundle."""
    s = evaluate(path)
    expected = "D10" if label.startswith("D10-") else label
    mode = label[4:] if label.startswith("D10-") else "stream-4"
    require(
        label in REPLAYS
        and s["case"] == expected
        and (s["mode"] == mode or (label in LONG_TAKES and s["mode"] == "stream-1"))
        and s["case_pass"],
        "Invalid run for public playback",
    )
    rows = records(path / "steps.jsonl")
    raw = records(path / "events.jsonl")
    commands = [e for e in raw if e["event"] == "command"]
    script = stimuli(expected)[0]
    require(len(commands) == len(script), "Unexpected command count")
    for c, p in zip(commands, script, strict=True):
        require(c["source"] in ("script", "asr", "control"), "Only scripted input")
        if "text" in p:
            require(c["text"] == p["text"], "Unapproved text")
        elif "control" in p:
            require(c["text"] == "Pause", "Unapproved control")
        else:
            require(
                expected in ("D07", "story")
                and p["audio_fixture"] == "zh-correction-01"
                and c["text"] == "还是橙汁不对改拿牛奶放进篮子",
                "Review the new audio fixture transcript",
            )
    start = rows[FIRST]["begin_ns"]
    meta = json.loads((path / "metadata.json").read_text())
    public = {
        key: meta[key]
        for key in (
            "case",
            "seed",
            "speed",
            "scene",
            "mode",
            "trial",
            "hz",
            "settle",
            "camera",
            "width",
            "height",
            "libero",
            "mujoco",
            "robosuite",
        )
    }
    if "policy" in meta:
        public["policy"] = meta["policy"]
    if meta.get("arm_protocol"):
        public["arm_protocol"] = meta["arm_protocol"]
    frames = {}
    with zipfile.ZipFile(path / "inference.zip") as z:
        for e in raw:
            if e["event"] == "worker_return":
                req = json.loads(z.read(f"{e['seq']:05}/input.json"))
                frames[str(req["step"])] = req["proposals"]
    return dict(
        format="streamrua.controls.v1",
        label=label,
        run=path.name,
        metadata=public,
        task_sha256=hashlib.sha256((path / "task.bddl").read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256(encode(meta["source"]).encode()).hexdigest(),
        snapshot_boxes=frames,
        events=[relative(e, start) for e in raw if e["event"] in EVENTS],
        steps=[relative(r, start) for r in rows],
    )


def dump(trace, folder):
    name = trace["label"]
    path = folder / (name + ".json.gz")
    folder.mkdir(parents=True, exist_ok=True)
    binary = gzip.compress(encode(trace).encode(), compresslevel=6, mtime=0)
    with path.open("xb") as f:
        f.write(binary)
    return hashlib.sha256(binary).hexdigest()


def load(label, folder):
    require(label in REPLAYS, "Unknown replay")
    digest = json.loads((folder / "manifest.json").read_text())[label]
    raw = (folder / (label + ".json.gz")).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == digest, "Trace integrity check failed")
    trace = json.loads(gzip.decompress(raw))
    require(
        trace["format"] == "streamrua.controls.v1" and trace["label"] == label,
        "Incorrect trace",
    )
    return trace


def replay(trace, full=False):
    from libero.libero import get_libero_path

    meta = trace["metadata"]
    require(
        meta["scene"] == TASK and meta["hz"] == 20 and meta["seed"] == 0,
        "Unexpected scenario",
    )
    task = (Path(get_libero_path("bddl_files")) / TASK).read_bytes()
    require(
        hashlib.sha256(task).hexdigest() == trace["task_sha256"],
        "Different LIBERO task version",
    )
    events = trace["events"]
    rows = trace["steps"]
    frames = {int(i): p for i, p in trace["snapshot_boxes"].items()}
    require(
        sum(e["event"] == "reset" for e in events) == 1
        and [e["status"] for e in events if e["event"] == "closed"] == ["complete"],
        "Incomplete episode",
    )
    require(not ownership(rows, events), "Wrong control owner")
    require(not stalls(rows[FIRST:]), "Stall in the recorded motion")
    require(
        all(
            r["step"] == i
            and r["begin_ns"] <= r["end_ns"]
            and (not i or rows[i - 1]["end_ns"] <= r["begin_ns"])
            for i, r in enumerate(rows)
        ),
        "Invalid clock or step order",
    )
    changes = timeline(rows, events)
    objects = {c: physical_outcome(rows, c) for c in CARTONS}
    checks, grasps, _, releases = check_case(
        meta["case"], rows, events, changes, objects, meta["mode"]
    )
    require(all(checks.values()), "Task checks failed")
    with tempfile.TemporaryDirectory(prefix="streamrua-") as tmp:
        d = Path(tmp)
        save(d / "metadata.json", meta)
        (d / "task.bddl").write_bytes(task)
        counts = reexecute(d, rows, events, frames, full)
    return dict(
        run=trace["run"],
        verified=True,
        simulation=counts,
        grasps=grasps,
        releases=releases,
        recorded_turn_ms=[
            round(c["turn_ms"], 3) for c in changes if c["turn_ms"] is not None
        ],
        custom_success=all(checks.values()),
        native_milk_success=rows[-1]["libero_success"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=REPLAYS)
    parser.add_argument(
        "--all-frames",
        action="store_true",
        help="Render and compare every single RGB frame",
    )
    parser.add_argument("--directory", type=Path, default=TRACE_DIR)
    args = parser.parse_args()
    print(
        json.dumps(replay(load(args.case, args.directory), args.all_frames), indent=2)
    )
