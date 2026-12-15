"""Build a static gallery and CPU replay files from explicitly named scripted episodes."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
import zipfile
from pathlib import Path

import av
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from seek import index as seek_index
from tools.motion_report import write as write_motion
from traces import LABELS, collect, dump
from streamrua.audit import FIRST, evaluate, timeline
from streamrua.evidence import encode, save
from streamrua.physics import JUICE, MILK
from streamrua.replay import require, verify

TARGETS = {JUICE: "juice", MILK: "milk", None: ""}


def millisecond(ns):
    return round(ns / 1e6, 3)


def sequence(trace):
    rows, events = trace["steps"], trace["events"]
    changes = timeline(rows, events)
    commands = [e for e in events if e["event"] == "command"]
    calls = {
        (e["seq"], e["index"]): e["text"] for e in events if e["event"] == "arm_call"
    }
    forwards = [
        [
            e["worker"],
            millisecond(e["forward_start_ns"]),
            millisecond(e["forward_end_ns"]),
            e["version"],
            e["kind"],
        ]
        for e in events
        if e["event"] == "worker_return"
    ]
    joins = {e["version"]: e.get("join") for e in events if e["event"] == "handover"}
    schedule = []
    for cmd, c in zip(commands, changes, strict=True):
        item = dict(
            text=cmd["text"],
            version=cmd["version"],
            source=cmd["source"],
            at=millisecond(cmd["received_ns"]),
            step=cmd["step"],
            active=cmd["active"],
        )
        if c["committed"]:
            item.update(
                intent=c["intent"],
                commit=c["commit_step"],
                start=millisecond(c["commit_ns"]),
            )
            if c.get("seq"):
                item["returned"] = millisecond(c["returned_ns"])
                item["previous_steps"] = c["prior_steps"]
                item["during_forward"] = c["steps_in_forward"]
                item["join_cycles"] = (joins.get(c["version"]) or {}).get("cycles", 0)
            if c["turn_ms"] is not None and cmd["phase"] == "approach":
                item["turn"] = millisecond(c["turn_ns"])
                item["turn_step"] = c["turn_step"]
        schedule.append(item)
    voice = [
        [millisecond(e["at_ns"]), e["event"][6:], e.get("text", "")]
        for e in events
        if e["event"].startswith("voice_")
    ]
    # Each sample follows exactly one displayed motion frame. Positions in mm.
    samples = [
        [
            round(r["begin_ns"] / 1e6),
            r["step"],
            r["version"],
            r["phase"],
            TARGETS[r["target"]],
            round(math.hypot(*r["velocity"]) * 1000, 2),
            round(r["eef"][0] * 1000, 2),
            round(r["eef"][1] * 1000, 2),
            round(r["eef"][2] * 1000, 2),
            next((TARGETS[o] for o, c in r["contacts"].items() if c["grasp"]), ""),
            calls[(r["arm"]["seq"], r["arm"]["index"])] if r.get("arm") else None,
        ]
        for r in rows[FIRST:]
    ]
    return dict(
        run=trace["run"],
        requests=schedule,
        voice=voice,
        samples=samples,
        forwards=forwards,
        policy=trace["metadata"].get("policy", "tools"),
    )


def arm_timings(path, trace):
    """Publish only whitelisted scalar timings. Exclude raw machine clocks."""
    results = []
    with zipfile.ZipFile(path / "inference.zip") as archive:
        for event in trace["events"]:
            if event["event"] != "arm_end":
                continue
            code = json.loads(archive.read(f"{event['seq']:05}/output.json"))["program"]
            stats = code.get("cache") or {}
            first = next(
                e
                for e in trace["events"]
                if e["event"] == "arm_call"
                and e["seq"] == event["seq"]
                and e["index"] == 0
            )
            origin = code["lines"][0]["decoded_ns"] - first["decoded_ns"]
            results.append(
                dict(
                    seq=event["seq"],
                    version=event["version"],
                    worker=next(
                        e["worker"]
                        for e in trace["events"]
                        if e["event"] == "worker_return" and e["seq"] == event["seq"]
                    ),
                    backend=code["backend"],
                    prompt_tokens=code["prompt_tokens"],
                    start_ms=millisecond(code["start_ns"] - origin),
                    ready_ms=millisecond(first["decoded_ns"]),
                    end_ms=millisecond(code["end_ns"] - origin),
                    tokens=len(code["ids"]),
                    lines=len(code["lines"]),
                    first_token_ms=millisecond(code["t_ns"][0] - code["start_ns"]),
                    first_call_ms=millisecond(
                        code["lines"][0]["decoded_ns"] - code["start_ns"]
                    ),
                    full_ms=millisecond(code["end_ns"] - code["start_ns"]),
                    superseded=event.get("superseded", False),
                    prefix_tokens=stats.get("prefix_tokens", 0),
                    reused_tokens=stats.get("reused_tokens", 0),
                    hit=stats.get("hit", False),
                )
            )
    return results


def proof(path, trace, media, data):
    # First two command frames, including the real prompt, crop order and logits.
    selected = []
    events = trace["events"]
    for e in events:
        if e["event"] != "handover" or e["seq"] is None:
            continue
        v = e["version"]
        with zipfile.ZipFile(path / "inference.zip") as source:
            prefix = f"{e['seq']:05}/"
            q = json.loads(source.read(prefix + "input.json"))
            result = json.loads(source.read(prefix + "output.json"))
            selected.append(
                dict(
                    version=v,
                    step=q["step"],
                    proposals=q["proposals"],
                    intent=e["intent"],
                    **{
                        k: result[k]
                        for k in (
                            "prompt",
                            "tools",
                            "constrained_token",
                            "raw_top_text",
                            "selected",
                            "margin",
                            "min_margin",
                            "logits",
                            "token_count",
                            "rgb_sha256",
                        )
                    },
                )
            )
            for name in ["scene", "crop-1", "crop-2"]:
                (media / f"D01-v{v}-{name}.png").write_bytes(
                    source.read(prefix + name + ".png")
                )
    save(data / "d01-vision.json", selected)


def metrics(trace, s):
    result = {
        k: s[k]
        for k in (
            "run",
            "case",
            "mode",
            "steps",
            "motion_wall_s",
            "control_hz",
            "cameras_hz",
            "model_hz",
            "review_hz",
            "distinct_review_frames",
            "inferences",
            "stalls",
            "version_errors",
            "review_conflicts",
            "checks",
            "case_pass",
            "final_libero_success",
            "objects",
            "movement",
            "all_control_gaps_ms",
            "voice",
            "grasps",
            "releases",
        )
    }
    result["source_sha256"] = trace["source_sha256"]
    result["policy"] = trace["metadata"].get("policy", "tools")
    result["changes"] = timeline(trace["steps"], trace["events"])
    result["joins"] = [
        e["join"] for e in trace["events"] if e["event"] == "handover" and e["join"]
    ]
    return result


def visual(media, film):
    source = film / "streamrua.mp4"
    for name in (
        "D07.mp4",
        "D10.mp4",
        "streamrua.mp4",
        "cover.png",
        "film.en.vtt",
        "film.zh.vtt",
    ):
        shutil.copyfile(film / name, media / name)
    # A real-time short loop for Markdown viewers. Preserve the original intervals,
    # including slow frames. The full film remains the authoritative recording.
    meta = json.loads((film / "film.json").read_text())
    begin = meta["chapters"][1]["start_ms"] + 4750
    end = begin + 11400
    pts = []
    frames = []
    with av.open(str(source)) as src:
        for f in src.decode(video=0):
            stamp = round(f.time * 1000)
            if stamp < begin:
                continue
            pts.append(stamp)
            if stamp >= end:
                break
            frames.append(f.to_image().resize((896, 504), Image.Resampling.LANCZOS))
    lengths = [b - a for a, b in zip(pts, pts[1:])]
    frames[0].save(
        media / "handoff.webp",
        save_all=True,
        append_images=frames[1:],
        quality=78,
        method=3,
        loop=0,
        duration=lengths,
        allow_mixed=True,
    )
    with Image.open(media / "handoff.webp") as webp:
        require(webp.is_animated and webp.n_frames == len(frames), "Incomplete preview")
        for index in range(webp.n_frames):
            webp.seek(index)
            webp.load()
            require(webp.info["duration"] == lengths[index], "Loop timing changed")
    meta["preview"] = dict(start_ms=pts[0], end_ms=pts[-1], frames=len(frames))
    return meta


def build(root, selection, film, output):
    chosen = json.loads(selection.read_text())
    require(set(chosen) == set(LABELS), "Incomplete selection")
    output.mkdir(exist_ok=False, parents=True)
    media = output / "media"
    media.mkdir()
    data = output / "data"
    data.mkdir()
    save(data / "selection.json", chosen)
    tdir = data / "traces"
    digests = {}
    demos = {}
    measurements = {}
    for label in LABELS:
        path = (root / chosen[label]).resolve()
        require(root.resolve() in path.parents, "Run outside root")
        print("Checking", label, path.name, flush=True)
        verify(path)
        trace = collect(path, label)
        digests[label] = dump(trace, tdir)
        summary = evaluate(path)
        measurements[label] = metrics(trace, summary)
        timings = arm_timings(path, trace)
        measurements[label]["arm_programs"] = timings
        if label == "D01":
            proof(path, trace, media, data)
        if len(label) == 3 and label[0] == "D":
            demos[label] = sequence(trace)
            demos[label].update(
                native=summary["final_libero_success"],
                calls_hz=summary["model_hz"],
                reviews=sum(summary["distinct_review_frames"].values()),
                programs=timings,
            )
            if label not in ("D07", "D10"):
                shutil.copyfile(path / "realtime.mp4", media / (label + ".mp4"))
    save(tdir / "manifest.json", digests)
    write_motion(tdir, data)
    save(data / "episodes.json", measurements)
    movie = visual(media, film)
    require(
        movie["chapters"][0]["run"] == demos["D07"]["run"]
        and movie["chapters"][1]["run"] == demos["D05"]["run"],
        "Film run mismatch",
    )
    require(
        movie["comparison"] + "/" + movie["grid"]["runs"][-1] == chosen["D10"],
        "Comparison mismatch",
    )
    save(data / "film.json", movie)
    (data / "seek.js").write_text(seek_index(media))
    demos["D10"]["grid"] = movie["grid"]
    demos["D10"]["comparison"] = movie["comparison"]
    demos["D10"]["chapters"] = [
        {k: chapter[k] for k in ("start_ms", "end_ms")} for chapter in movie["chapters"]
    ]
    (data / "viewer.js").write_text("window.EPISODES=" + encode(demos) + ";\n")
    save(
        data / "media-sha256.json",
        {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(media.iterdir())
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("film", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--selection", type=Path, default=ROOT / "docs/data/selection.json")
    build(**vars(p.parse_args()))
