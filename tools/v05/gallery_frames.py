"""Render each real sample at most once. No policy, task reset or physics stepping."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from itertools import pairwise
from pathlib import Path

from streamrua.bench.recorder import hashfile, save
from streamrua.v05.audit import demand, load, rows, verify_files

from .exposures import grid


def ease(t):
    t = max(0, min(1, t))
    return t**3 * (10 - 15 * t + 6 * t * t)


def lens(times, hands, origin, end):
    """Ease just the spectator lens toward the filmed TCP. Never interpolate a robot."""
    import numpy as np

    wall = (np.asarray(times, dtype=np.float64) - origin) / 1e9
    points = np.asarray(hands) + [-0.6, 0, 0]  # Panda base to world
    length = (end - origin) / 1e9
    wide = np.array([122, -21.5, 1.89, -0.15, -0.06, 0.204])
    for t in wall:
        w = np.exp(-0.5 * ((wall - t) / 2.3) ** 2)
        x, y, z = np.average(points, weights=w, axis=0)
        follow = np.array(
            [
                116 - 12 * t / length,
                -28,
                1.06,
                0.83 * x - 0.018,
                0.82 * y - 0.013,
                0.087 + z * 0.24,
            ]
        )
        amount = ease((t - 1) / min(24, length / 2)) * ease((length - t) / 9)
        yield (wide + amount * (follow - wide)).tolist()


def panda(root, keys, optics):
    import json

    from streamrua.v05.libero.observer import Observer
    from streamrua.v05.libero.trace import load_sim, restore

    model, data = load_sim(root)
    want = iter(zip(keys, optics, strict=True))
    idx, params = next(want)
    with closing(Observer(model)) as view, (root / "states.jsonl").open() as source:
        for n, line in enumerate(source):
            if n != idx:
                continue
            r = json.loads(line)
            demand(r["step"] == n, "Changed solver order")
            restore(model, data, r["state"])
            view.camera.azimuth, view.camera.elevation, view.camera.distance = params[
                :3
            ]
            view.camera.lookat[:] = params[3:]
            yield n, view.draw(data)
            idx, params = next(want, (None, None))
            if idx is None:
                return
    raise ValueError("Missing recorded pose")


def window(args):
    root, out, keys, optics = args
    if optics:
        images = panda(root, keys, optics)
    else:
        from streamrua.v05.twin.showcase import replay_samples

        images = replay_samples(root, keys)
    block = []
    for idx, (sample, image) in zip(keys, images, strict=True):
        demand(idx == sample and image.size == (1920, 1080), "Invalid spectator frame")
        file = out / f"{idx:06d}.png"
        with file.open("xb") as stream:
            image.convert("RGB").save(stream, format="PNG", compress_level=1)
        block.append((idx, file.name, hashfile(file)))
    return block


def freeze(root, out, workers):
    root, out = root.resolve(), out.resolve()
    demand(not out.is_relative_to(root), "Write outside the sealed run")
    verify_files(root)
    ticket = load(root / "ticket.json")
    demand(ticket["settings"]["showcase"], "Select one gallery run")
    scene = ticket["scene"]
    events = rows(root / "events.jsonl")
    origin = next(i["start_ns"] for i in events if i["event"] == "speech")
    if ticket["settings"].get("task") == "handoff":
        # Speech continues over the last recorded pose after the control clock
        # stops. An interrupted take has no settled event and stays interrupted.
        end = max(i["ns"] for i in events if i["event"] in ("settled", "playback"))
    else:
        end = next(i["ns"] for i in events if i["event"] == "settled")
    samples = rows(root / "states.jsonl")
    times = [s["end"] for s in samples]
    optics = None
    if scene == "libero":
        keys = list(range(len(samples)))
        optics = list(lens(times, [s["state"]["eef"] for s in samples], origin, end))
    elif scene == "twin":
        from streamrua.v05.twin.feedback import sample_times

        times = sample_times(root, samples)
        keys = grid(times, origin)
    else:
        demand(scene == "dojo", "Unknown simulation")
        records = rows(root / "frames.jsonl")
        keys = [x["step"] for x in records]
        demand(keys[0] == 0 and keys[-1] == len(samples) - 1, "Incomplete native film")
    demand(times[0] <= origin <= times[-1] <= end, "Exposure clock")
    demand(all(x < y for x, y in pairwise(times)), "Exposure order")
    out.mkdir(parents=True, exist_ok=False)
    if scene == "dojo":
        frames = [
            [x["step"], times[x["step"]], x["path"], x["sha256"]] for x in records
        ]
    else:
        workers = min(workers, len(keys))
        cuts = [i * len(keys) // workers for i in range(workers + 1)]
        tasks = [
            (root, out, keys[a:b], optics[a:b] if optics else None)
            for a, b in pairwise(cuts)
        ]
        frames = []
        with ProcessPoolExecutor(workers) as pool:
            for group in pool.map(window, tasks):
                frames.extend([n, times[n], path, sha] for n, path, sha in group)
                print(f"{len(frames)} / {len(keys)} native poses", flush=True)
    demand([i[0] for i in frames] == keys, "Missing or reordered samples")
    save(
        out / "exposures.json",
        {
            "scene": scene,
            "origin_ns": origin,
            "end_ns": end,
            "source_sha256": hashfile(root / "receipts.json"),
            "frames": frames,
            "camera": optics or "fixed",
            "frame_count": len(frames),
            "source": "native" if scene == "dojo" else "recorded rigid transforms",
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    if args.workers < 1:
        p.error("--workers must be positive")
    freeze(args.root, args.out, args.workers)
