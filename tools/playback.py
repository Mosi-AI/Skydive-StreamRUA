"""Decode all distributed films against the public simulation clocks, offline."""

from __future__ import annotations

import argparse
from bisect import bisect_right
import json
from pathlib import Path
import sys

import av

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from streamrua.evidence import save
from tools.check_pairs import FIRST, require
from tools.longtake import inspect_audio
from tools.traces import TRACE_DIR, load

MEDIA = ROOT / "docs/media"


def comparison(meta, traces):
    """Independently rebuild the union of actual frame times for the grid."""
    left, right = meta["alignment_ms"]
    clocks = []
    for label, run in zip(traces, meta["runs"], strict=True):
        trace = load(label, TRACE_DIR)
        require(trace["run"].split("/")[-1] == run, label + " run")
        edit = next(
            e["received_ns"]
            for e in trace["events"]
            if e["event"] == "command" and e["version"] == 2
        )
        clocks.append(
            [round((r["begin_ns"] - edit) / 1e6) for r in trace["steps"][FIRST:]]
        )
    union = sorted({left} | {t for clock in clocks for t in clock if left < t < right})
    samples = [
        [t, *[FIRST + bisect_right(clock, t) - 1 for clock in clocks]] for t in union
    ]
    require(all(x >= FIRST for x in samples[0][1:]), "Comparison started before motion")
    require(
        samples == meta["samples"], "Grid contains a missing, early or invented step"
    )
    return [meta["start_ms"] + t - left for t in union]


def expected():
    from experiments.models.rollouts import COLLECTION

    film = json.loads((ROOT / "docs/data/film.json").read_text())
    timestamps, voice = {}, {}
    for name in [f"D{i:02d}" for i in range(1, 10)] + [
        "story",
        "inspection",
        "boomerang",
    ]:
        trace = load(name, TRACE_DIR)
        rows = trace["steps"][FIRST:]
        require(rows[0]["begin_ns"] == 0, name + " origin")
        timestamps[name] = [round(r["begin_ns"] / 1e6) for r in rows]
        if name in {"D05", "D07", "D08"}:
            timestamps["stage-" + name] = timestamps[name]
        for e in trace["events"]:
            if e["event"] == "voice_start":
                require(name not in voice, name + " repeated speech")
                voice[name] = round(e["at_ns"] * 16000 / 1e9)
    require(set(voice) == {"story", "D07"}, "Unexpected speech fixture")
    voice["stage-D07"] = voice["streamrua"] = voice["D07"]
    labels = ["D10-serial-1", "D10-event-1", "D10-stream-1", "D10"]
    timestamps["D10"] = comparison(film["grid"], labels)
    clip = []
    start = 0
    for name, chapter in zip(("D07", "D05"), film["chapters"][:2], strict=True):
        trace = load(name, TRACE_DIR)
        require(chapter["run"] == trace["run"], name + " clip")
        end = start + round(trace["steps"][-1]["end_ns"] / 1e6)
        require(
            (chapter["start_ms"], chapter["end_ms"]) == (start, end),
            name + " chapter times",
        )
        clip.extend(start + t for t in timestamps[name])
        start = end
    last = film["chapters"][2]
    require(last["start_ms"] == start, "Incorrect comparison start")
    timestamps["streamrua"] = clip + comparison(last, [labels[0], labels[-1]])
    # The CPU layout experiment generates a complete program before movement.
    # Its films use MuJoCo time, never wall-clock latency.
    layouts = json.loads((ROOT / "docs/data/layouts.json").read_text())
    for digest, movie in layouts["media"].items():
        rows = [r for r in layouts["trials"] if r["trajectory_sha256"] == digest]
        require(rows and movie["hz"] == 20, "Layout provenance")
        steps = rows[0]["steps"]
        require(all(r["steps"] == steps for r in rows), "Different clip length")
        timestamps[Path(movie["file"]).stem] = [i * 50 for i in range(steps + 1)]
    branches = json.loads((ROOT / "docs/data/branches.json").read_text())
    for r in branches["trials"]:
        movie = branches["media"][r["held"] + "-" + r["edit"]]
        first = r["requests"][1]["step"]
        require(movie["first"] == first and movie["hz"] == 20, "Branch time base")
        times = [50 * (k - first) for k in range(first, r["steps"] + 1)]
        require(len(times) == movie["frames"], "Branch clip length")
        timestamps[Path(movie["file"]).stem] = times
    for group in COLLECTION:
        batch = json.loads((ROOT / "docs/data" / (group + ".json")).read_text())
        for episode in batch["episodes"]:
            key = f"gpu-{group}-{episode['case']}"
            timestamps[key] = [round(s["start_ns"] / 1e6) for s in episode["controls"]]
    return timestamps, voice


def check_files():
    times, voice = expected()
    hashes = json.loads((ROOT / "docs/data/media-sha256.json").read_text())
    require(
        {k + ".mp4" for k in times} == {k for k in hashes if k.endswith(".mp4")},
        "Movie list",
    )
    movies = {}
    for name, wanted in sorted(times.items()):
        path = MEDIA / (name + ".mp4")
        with av.open(str(path)) as container:
            require(len(container.streams.video) == 1, name + " video track")
            require(
                len(container.streams.audio) == int(name in voice),
                name + " audio track",
            )
            stream = container.streams.video[0]
            stream.thread_count = 2
            pts = [f.pts * f.time_base * 1000 for f in container.decode(video=0)]
            require(pts == wanted, name + " differs from actual step times")
            require(all(b > a for a, b in zip(pts, pts[1:])), name + " PTS order")
            movies[name] = dict(
                frames=len(pts),
                last_pts_ms=int(pts[-1]),
                size=[stream.width, stream.height],
                audio=inspect_audio(path, voice[name]) if name in voice else None,
            )
            print(name, len(pts), "timestamps checked", flush=True)
    return dict(
        movies=movies,
        frames=sum(m["frames"] for m in movies.values()),
        audio_tracks=len(voice),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = check_files()
    if args.output:
        save(args.output, result)
    print(
        result["frames"],
        "video frames and",
        result["audio_tracks"],
        "audio tracks verified",
    )
