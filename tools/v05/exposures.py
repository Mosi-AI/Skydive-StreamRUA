"""Index a single physical recording for presentation. No inference or scene steps."""

from __future__ import annotations

import argparse
import itertools
from bisect import bisect_right
from pathlib import Path

from PIL import Image

from streamrua.bench.recorder import hashfile, save
from streamrua.v05.audit import demand, load, rows, verify_files

FPS = 30
SEC = 1_000_000_000


def grid(times, origin, hz=FPS):
    """Indices of the latest completed physics samples on a wall-clock grid."""
    demand(times[0] <= origin <= times[-1], "Origin outside source")
    demand(all(a < b for a, b in itertools.pairwise(times)), "Nonmonotonic clock")
    chosen = {0, len(times) - 1}
    for i in range(1 + (times[-1] - origin) * hz // SEC):
        chosen.add(bisect_right(times, origin + i * SEC // hz) - 1)
    return sorted(chosen)


def source(run, scene, origin):
    if scene == "libero":
        from streamrua.v05.libero.adapter import replay_frames

        times = [r["end"] for r in rows(run / "states.jsonl")]
        return times, list(range(len(times))), replay_frames
    if scene == "twin":
        from streamrua.v05.twin.adapter import replay_samples, sample_times

        times = sample_times(run)
        return times, grid(times, origin), replay_samples
    if scene != "dojo":
        raise ValueError("Unexpected scene")
    # Native Isaac spectator exposures at the recorded pose. The recorded
    # exposure timestamps and control samples are both retained.
    exposures = rows(run / "frames.jsonl")
    times = [row["end"] for row in rows(run / "states.jsonl")]
    return times, [e["step"] for e in exposures], None


def freeze(run, target):
    run, target = run.resolve(), target.resolve()
    demand(not target.is_relative_to(run), "Keep recordings sealed")
    verify_files(run)
    demand(not (run / "failed.json").exists(), "Incomplete recording")
    events = rows(run / "events.jsonl")
    t0 = next(e for e in events if e["event"] == "speech")["start_ns"]
    end = next(e for e in events if e["event"] == "settled")["ns"]
    scene = load(run / "meta.json")["scene"]
    ticket = load(run / "ticket.json")
    times, indices, render = source(run, scene, t0)
    demand(indices[0] == 0 and indices[-1] == len(times) - 1, "Incomplete camera span")
    demand(times[0] <= t0 <= times[-1] <= end, "Clock mismatch")
    demand(all(a < b for a, b in itertools.pairwise(times)), "Unordered samples")
    stamp = {
        "scene": scene,
        "attempt": ticket["attempt"],
        "commit": ticket["commit"],
        "origin_ns": t0,
        "end_ns": end,
        "source_sha256": hashfile(run / "receipts.json"),
        "frame_count": len(indices),
        "source": "native" if render is None else "recorded rigid transforms",
    }
    frames = []
    target.mkdir(parents=True, exist_ok=False)
    if render is not None:
        for i, (idx, image) in enumerate(render(run, indices)):
            demand(indices[i] == idx, "Wrong physical sample")
            demand(image.size == (1920, 1080), "Expected native 1080p")
            path = target / f"{idx:06d}.png"
            with path.open("xb") as out:
                image.convert("RGB").save(out, format="PNG", compress_level=2)
            frames.append([idx, times[idx], path.name, hashfile(path)])
            if i % 100 == 0:
                print(scene, i + 1, "of", len(indices), flush=True)
    else:
        for row in rows(run / "frames.jsonl"):
            path = run / row["path"]
            idx = row["step"]
            demand(hashfile(path) == row["sha256"], "Camera checksum")
            with Image.open(path) as im:
                demand(im.size == (1920, 1080), "Unexpected source dimensions")
            frames.append([idx, times[idx], row["path"], row["sha256"]])
    demand([r[0] for r in frames] == indices, "Missing display samples")
    demand(all(b[1] > a[1] for a, b in itertools.pairwise(frames)), "Exposure order")
    save(target / "exposures.json", {**stamp, "frames": frames})
    print(stamp, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    freeze(args.recording, args.target)
