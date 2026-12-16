"""Match recorded LIBERO controls to the local Chromium driver. No GPU needed."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from streamrua.audit import evaluate, records, xy
from streamrua.evidence import encode, save
from streamrua.physics import MILK, JUICE
from tools.browser_measure import measure


def line(arm):
    return [arm["seq"], arm["index"]] if arm else None


def action_evidence(folder, rows, events, turn):
    """Keep only accepted arm programs and relative times, never user input."""
    workers = json.loads((folder / "replicas.json").read_text())["workers"]
    origin = turn["received_ns"]
    used = {r["arm"]["seq"] for r in rows if r.get("arm")}
    calls = [
        [e["seq"], e["index"], e["at_ns"] - origin, e["text"]]
        for e in events
        if e["event"] == "arm_call" and e["seq"] in used
    ]
    return dict(
        weights=sorted({w["weights_sha256"] for w in workers}),
        models=sorted({w["model"] for w in workers}),
        replicas=len(workers),
        seq=turn["seq"],
        calls=calls,
        clocks={
            name: turn[name + "_ns"] - origin
            for name in (
                "queued",
                "assigned",
                "snapshot",
                "forward_start",
                "forward_end",
                "returned",
                "received_action",
                "validation",
            )
        },
    )


def report(folder, metrics, portable=None):
    session = evaluate(folder)
    if session["case"] != "live" or session["mode"] != "stream-4":
        raise ValueError("Use a live stream-4 episode")
    data = json.loads(metrics.read_text())
    rows = records(folder / "steps.jsonl")
    events = records(folder / "events.jsonl")
    meta = json.loads((folder / "metadata.json").read_text())
    commands = [e for e in events if e["event"] == "command"]
    turn = session["changes"][-1]
    if turn.get("turn_ms") is None:
        raise ValueError("The browser test needs a measured change from juice to milk")
    origin = turn["received_ns"]
    cmd = commands[-1]
    key = audio = None
    if cmd["source"] == "web":
        action = next(a for a in data["actions"] if a["version"] == cmd["version"])
        # A queued edit can be merged before the server sees it. Never rely on
        # equality of keyboard event indices and HTTP acknowledgement indices.
        keys = [k for k in data["keys"] if k["at"] <= action["at"]]
        if action["text"] != cmd["text"] or not keys or keys[-1]["key"] != "Enter":
            raise ValueError("Browser command differs from the server")
        key = keys[-1]["at"]
    if data["test"] == "voice":
        spoken = [
            a
            for a in data.get("utterances", [])
            if a.get("version") == cmd["version"] and not a.get("cancelled")
        ]
        finals = [e for e in events if e["event"] == "voice_final" and e.get("text")]
        ends = [e for e in events if e["event"] == "voice_end"]
        if (
            len(spoken) == len(finals) == len(ends) == 1
            and cmd["source"] == "asr"
            and cmd["text"] == finals[0]["text"]
            and {"end", "finalSeen", "firstSample"} <= spoken[0].keys()
        ):
            src = spoken[0]
            audio = dict(
                press=src["start"],
                first_sample=src["firstSample"],
                exact=cmd["text"] == "还是橙汁不对改拿牛奶放进篮子",
                release=src["end"],
                visible=src["finalSeen"],
                duration=ends[0]["audio_ms"],
                chunks=ends[0]["chunks"],
                partials=sum(
                    1 for e in events if e["event"] == "voice_partial" and e.get("text")
                ),
                server_end=ends[0]["at_ns"] - origin,
                server_final=finals[0]["at_ns"] - origin,
            )
    frames = []
    for f in data["frames"]:
        if f.get("arm") != rows[f["step"]].get("arm"):
            raise ValueError("The browser displayed a different arm instruction")
        frames.append(
            dict(
                step=f["step"],
                begin=f["begin_ns"] - origin,
                v=f["active"],
                phase=f["phase"],
                target=f["target"],
                line=line(f.get("arm")),
                **{k: f[k] for k in ("seen", "load", "draw", "present") if k in f},
            )
        )
    sample = dict(
        run=folder.name,
        browser=data["browser"],
        viewport=data["viewport"],
        test=data["test"],
        policy=meta.get("policy", "tools"),
        display_ms=meta.get("display_ms"),
        driver_complete=data.get("driverComplete", False),
        runtime=hashlib.sha256(encode(meta["source"]).encode()).hexdigest(),
        mode=session["mode"],
        case_pass=session["case_pass"],
        version=turn["version"],
        final_milk=session["final_libero_success"],
        commit=turn["commit_step"],
        frames=frames,
        key=key,
        audio=audio,
        errors=len(data["errors"]),
        faults=len(data["faults"]),
        sync=[[s["at"], s["after"], s["server"] - origin / 1e6] for s in data["sync"]],
        control=[
            dict(
                begin=r["begin_ns"] - origin,
                end=r["end_ns"] - origin,
                v=r["version"],
                phase=r["phase"],
                target=r["target"],
                line=line(r.get("arm")),
                waypoint=r.get("waypoint"),
                grip=r["action"][-1] if r.get("action") else None,
                milk=xy(r, MILK),
                juice=xy(r, JUICE),
            )
            for r in rows
        ],
    )
    if sample["policy"] == "arm":
        sample["action"] = action_evidence(folder, rows, events, turn)
    if sample["test"] == "burst":
        sample["requests"] = [
            [c["version"], c["received_ns"] - origin] for c in commands
        ]
        sample["retired"] = [
            [e["version"], e["cancelled_by"], e["returned_ns"] - origin]
            for e in events
            if e["event"] == "worker_return" and e.get("cancelled_by")
        ]
        sample["partial"] = [
            [
                e["version"],
                e["prefix_cancelled_by"],
                e["returned_ns"] - origin,
                e["prefix_length"],
            ]
            for e in events
            if e["event"] == "worker_return" and e.get("prefix_cancelled_by")
        ]
    result = measure(sample)
    if result["turn_step"] != turn["turn_step"]:
        raise ValueError("Turn detection differs from the server")
    if portable:
        save(portable, dict(sample=sample, report=result))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("metrics", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--portable",
        type=Path,
        help="New JSON file with relative clocks and a reproducible timing report",
    )
    args = parser.parse_args()
    result = report(args.run, args.metrics, args.portable)
    if args.output:
        save(args.output, result)
    print(json.dumps(result, indent=2))
    if not (result["text_window_pass"] or result["speech_window_pass"]):
        sys.exit(1)
