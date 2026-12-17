"""One continuous spectator camera reconstructed from sealed MuJoCo samples.

This process never invokes a simulator step. Only the spectator lens moves.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from contextlib import closing

from PIL import Image
import numpy as np

from streamrua.v05.libero.observer import Observer
from streamrua.v05.libero.trace import load_sim, restore
from ..exposures import rows, verify_files, load, hashfile, demand, save


def optics(t, cues, length):
    # Wide studio, table-height conversation, close hold, second pick, wide.
    # All keys are in wall seconds. Smootherstep keeps velocity continuous.
    keys = [
        (0, (119, -23, 1.945, -0.156, -0.064, 0.233)),
        (cues[1] + 2, (121, -24, 1.71, -0.145, -0.055, 0.21)),
        (cues[2], (119, -23, 1.045, -0.09, -0.052, 0.145)),
        (cues[3] + 2, (116, -25, 1.16, -0.074, -0.026, 0.161)),
        (cues[4] + 3, (112, -29, 1.08, -0.055, 0.014, 0.161)),
        (cues[6] + 1, (109, -23, 0.90, -0.041, 0.034, 0.149)),
        (cues[7] + 4, (113, -27, 1.01, -0.035, 0.066, 0.157)),
        (max(cues[7] + 4, length - 11), (106, -33, 1.046, -0.068, 0.083, 0.144)),
        (length, (109, -25, 1.91, -0.153, -0.051, 0.218)),
    ]
    for (u, a), (v, b) in zip(keys, keys[1:]):
        if t <= v and v > u:
            p = max(0, min(1, (t - u) / (v - u)))
            f = p * p * p * (10 + p * (-15 + 6 * p))
            return tuple(x + (y - x) * f for x, y in zip(a, b))
    return keys[-1][1]


def window(options):
    src, target, indices, cues, t0, length, preview = options
    model, data = load_sim(src)
    w, h = (704, 396) if preview else (1920, 1080)
    selected = set(indices)
    recorded = []
    with (
        closing(Observer(model, width=w, height=h)) as view,
        (src / "states.jsonl").open() as lines,
    ):
        for idx, line in enumerate(lines):
            if idx > indices[-1]:
                break
            if idx not in selected:
                continue
            r = json.loads(line)
            demand(idx == r["step"], "Lost sample")
            restore(model, data, r["state"])
            t = max(0.0, (r["end"] - t0) / 1e9)
            az, elev, dist, x, y, z = optics(t, cues, length)
            view.camera.azimuth = az
            view.camera.elevation = elev
            view.camera.distance = dist
            view.camera.lookat[:] = (x, y, z)
            image = view.draw(data)
            path = target / f"{idx:06d}.png"
            with path.open("xb") as out:
                image.save(out, format="PNG", compress_level=1)
            recorded.append([idx, r["end"], path.name, hashfile(path)])
    return recorded


def expose(src, target, workers, preview):
    src, target = src.resolve(), target.resolve()
    demand(not target.is_relative_to(src), "Keep source sealed")
    verify_files(src)
    ticket = load(src / "ticket.json")
    demand(ticket["settings"].get("task") == "breakfast", "Different recording")
    events = rows(src / "events.jsonl")
    times = [r["end"] for r in rows(src / "states.jsonl")]
    stamps = [e["start_ns"] for e in events if e["event"] == "speech"]
    t0 = stamps[0]
    end = next(e["ns"] for e in events if e["event"] == "settled")
    cues = [(t - t0) / 1e9 for t in stamps]
    length = (end - t0) / 1e9
    target.mkdir(parents=True, exist_ok=False)
    indices = list(range(len(times)))
    if preview:
        instants = [
            0,
            cues[1] + 3,
            cues[2] + 0.2,
            cues[3],
            cues[4],
            cues[5] + 1,
            cues[6] + 0.2,
            cues[7],
            cues[7] + 8,
            0.5 * (cues[7] + length),
            length - 8,
            length,
        ]
        indices = [
            int(np.searchsorted(times, t0 + t * 1e9, side="right") - 1) if t else 0
            for t in instants
        ]
    count = len(indices)
    with ProcessPoolExecutor(workers) as pool:
        groups = pool.map(
            window,
            [
                (
                    src,
                    target,
                    indices[i * count // workers : (i + 1) * count // workers],
                    cues,
                    t0,
                    length,
                    preview,
                )
                for i in range(workers)
            ],
        )
        frames = [f for g in groups for f in g]
    demand([r[0] for r in frames] == indices, "Coverage mismatch")
    if preview:
        sheet = Image.new("RGB", (3 * 512, 4 * 288))
        for j, (_, _, p, _) in enumerate(frames):
            with Image.open(target / p) as image:
                sheet.paste(image.resize((512, 288)), (512 * (j % 3), 288 * (j // 3)))
        sheet.save(target / "review.jpg", quality=93)
        return
    save(
        target / "exposures.json",
        dict(
            scene="libero",
            attempt=ticket["attempt"],
            commit=ticket["commit"],
            origin_ns=t0,
            end_ns=end,
            source_sha256=hashfile(src / "receipts.json"),
            frame_count=count,
            source="MuJoCo forward kinematics of recorded qpos",
            frames=frames,
        ),
    )
    print("Verified poses", count, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("target", type=Path)
    p.add_argument("--preview", action="store_true")
    p.add_argument("--workers", type=int, choices=range(1, 13), default=4)
    args = p.parse_args()
    expose(args.source, args.target, args.workers, args.preview)
