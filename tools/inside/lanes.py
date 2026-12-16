"""Pin every displayed token, camera frame and arm control to one recorded clock."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import zipfile

from tools.check_pairs import require
from tools.inside.story import DATA, event, lanes, load, models, traces
from tools.origin import decode, EOS, VOCAB


def export_clocks(root, recordings, ep):
    """Only read the scripted corrections already selected for the narrative."""
    clocks = {}
    for name, trace in recordings.items():
        folder = root / trace["run"]
        require(folder.resolve().parent == root.resolve(), "Unexpected recording path")
        with zipfile.ZipFile(folder / "inference.zip") as archive:
            entries = {}
            for c in ep[name]["commands"][1:]:
                seq = c["seq"]
                program = json.loads(archive.read(f"{seq:05d}/output.json"))["program"]
                require(
                    program["prompt"] == c["program"]["prompt"]
                    and program["text"] == c["program"]["text"],
                    "Different motion request",
                )
                entries[str(seq)] = [
                    stamp - program["start_ns"] for stamp in program["t_ns"]
                ]
            clocks[name] = entries
    return clocks


def tokens(cmd, trace, base, delays, ids):
    seq, program = cmd["seq"], cmd["program"]
    start = (
        event(trace, "worker_return", seq=seq)["forward_end_ns"]
        + program["start_delay_ns"]
    )
    require(
        len(delays) == len(ids) == program["tokens"]
        and all(type(t) is int and t > 0 for t in delays)
        and all(x < y for x, y in zip(delays, delays[1:]))
        and delays[-1] <= program["generation_ns"]
        and decode(ids) == program["text"],
        "Motion token clock",
    )
    for line in program["lines"]:
        stamp = start + delays[line["token_end"] - 1]
        recorded = event(trace, "arm_call", seq=seq, index=line["index"])
        require(
            stamp == recorded["decoded_ns"]
            and recorded["token_end"] == line["token_end"],
            "Motion line clock",
        )
    return dict(
        seq=seq,
        v=cmd["version"],
        start=round((start - base) / 1e6, 3),
        first=round(
            (start - base + delays[program["lines"][0]["token_end"] - 1]) / 1e6, 3
        ),
        token_ns=delays,
        pieces=["" if i == EOS else VOCAB[i] for i in ids],
        at=[round((start - base + d) / 1e6, 3) for d in delays],
    )


def intervals(rows, first, last, clock):
    """Include the predecessor which was already current when the window opens."""
    # Detached renders outside the window can finish out of order. At its
    # left edge use the newest physical step that has actually finished.
    before = max((r for r in rows[13:] if clock(r) <= first), key=lambda r: r["step"])
    relevant = [before, *(r for r in rows[13:] if first < clock(r) < last)]
    require(
        all(
            clock(x) < clock(y) and x["step"] + 1 == y["step"]
            for x, y in zip(relevant, relevant[1:])
        ),
        "Frame order",
    )
    return relevant


def build(clocks, recordings, ep):
    refs = {
        (r["run"], r["seq"]): r["saved_ids"]
        for r in load(DATA / "stock.json")["pairs"]
        if "saved_ids" in r
    }
    require(
        clocks["D05"]["29"] == load(DATA / "inside-motion.json")["token_ns"],
        "Different narration clock",
    )
    series = {}
    for name, trace in recordings.items():
        data = lanes(trace)
        start, end = data["first"], data["last"]
        rows = trace["steps"]
        base = event(trace, "command", version=2)["received_ns"]

        def ms(value, origin=base):
            return round((value - origin) / 1e6, 3)

        program = []
        for c in ep[name]["commands"][1:]:
            seq = c["seq"]
            program.append(
                tokens(c, trace, base, clocks[name][str(seq)], refs[trace["run"], seq])
            )
        switch = event(trace, "handover", version=data["task"]["version"])
        step = data["step"]
        join = switch["join"]
        require(switch["step"] == step - 1, "Incorrect switch boundary")
        if join:
            require(
                join["start"]
                == [rows[step - 1][k] for k in ("eef", "velocity", "acceleration")]
                and max(join["start_errors"] + join["end_errors"]) < 1e-8,
                "Incorrect boundary conditions",
            )
        else:
            require(
                name == "D08"
                and rows[step - 1]["arm"]["call"] == rows[step]["arm"]["call"],
                "Unchanged waypoint required",
            )
        controls = [
            dict(
                step=r["step"],
                at=ms(r["begin_ns"]),
                owner=r["version"],
                index=r["arm"]["index"],
                action=r["action"],
                # This action is submitted at begin_ns. Its resulting pose is
                # not known until end_ns. Use the preceding state throughout.
                pose=rows[r["step"] - 1]["eef"],
                velocity=rows[r["step"] - 1]["velocity"],
                acceleration=rows[r["step"] - 1]["acceleration"],
                speed=round(1000 * math.hypot(*rows[r["step"] - 1]["velocity"]), 2),
            )
            for r in intervals(rows, start, end, lambda r: ms(r["begin_ns"]))
        ]
        cameras = [
            dict(step=r["step"], at=ms(r["render_ns"]), pts=round(r["begin_ns"] / 1e6))
            for r in intervals(rows, start, end, lambda r: ms(r["render_ns"]))
        ]
        require(
            all(
                t["owner"]
                == (1 if t["at"] < data["pivot"] else data["task"]["version"])
                for t in controls
            )
            and all(t["speed"] > 0 for t in controls)
            and all(len(t["action"]) == 7 for t in controls)
            and all(f["at"] >= ms(rows[f["step"]]["end_ns"]) for f in cameras),
            "Invalid handover window",
        )
        series[name] = dict(
            run=trace["run"],
            program=program,
            controls=controls,
            cameras=cameras,
            cycles=join["cycles"] if join else 0,
        )
    return series


def audit(payload):
    clocks = {
        k: {str(r["seq"]): r["token_ns"] for r in v["program"]}
        for k, v in payload.items()
    }
    expected = build(clocks, traces(), models())
    require(payload == expected, "Incorrect time, token, action or camera")
    return {
        name: dict(
            requests=len(v["program"]),
            steps=len(v["controls"]),
            tokens=sum(len(p["at"]) for p in v["program"]),
            frames=len(v["cameras"]),
        )
        for name, v in expected.items()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.runs:
        if not args.output:
            parser.error("Choose a fresh --output file")
        recordings, ep = traces(), models()
        result = build(export_clocks(args.runs, recordings, ep), recordings, ep)
        with args.output.open("x", encoding="utf8") as out:
            print(json.dumps(result, separators=(",", ":"), allow_nan=False), file=out)
    else:
        result = load(DATA / "handover.json")
    print(json.dumps(audit(result), indent=2))
