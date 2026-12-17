"""Additional optical views for three short inserts. Never integrates dynamics.

Every input is a rigid frame already present in the original take. The only
continuous motion generated here is the motion of the virtual cinema camera.
These views have no role in model input, control, acceptance or timing.
"""

from __future__ import annotations

import argparse
import itertools
import json
from bisect import bisect_right
from pathlib import Path

import numpy as np

from streamrua.bench.recorder import hashfile
from streamrua.v05.audit import demand, load, rows, verify_files

from .exposures import FPS, SEC

# (scene, first frame on original 30 Hz presentation clock, edit frames, rate)
INSERTS = {
    "pinch": ("libero", 693, 52, 1),
    "lift": ("libero", 844, 58, 1),
    "transfer": ("twin", 1265, 103, 2),
}


def schedule(stamps, zero, start, frames, rate):
    demand(stamps and stamps[0] <= zero, "Missing opening exposure")
    demand(all(x < y for x, y in itertools.pairwise(stamps)), "Unordered camera")
    demand(start >= 0 and frames > 1 and rate > 0, "Invalid insert")
    for i in range(frames):
        src = start + i * rate
        target = zero + src * SEC // FPS
        demand(target <= stamps[-1], "Out of range")
        index = bisect_right(stamps, target) - 1
        u = i / (frames - 1)
        yield src, index, (1 - np.cos(np.pi * u)) * 0.5


def panda(source, exams):
    from streamrua.v05.libero.observer import Observer
    from streamrua.v05.libero.trace import load_sim, restore

    model, data = load_sim(source)
    states = rows(source / "states.jsonl")
    camera = Observer(model)
    try:
        for key, i, u in exams:
            restore(model, data, states[i]["state"])
            lens = camera.camera
            if key == "pinch":
                lens.azimuth = 137 + 17 * u
                lens.distance = 0.795 - 0.096 * u
                lens.elevation = -14 + 6 * u
                lens.lookat[:] = (-0.022, -0.165, 0.127)
            else:
                demand(key == "lift", "Unknown view")
                lens.azimuth = 104 + 9 * u
                lens.distance = 0.745 + 0.060 * u
                lens.elevation = -9 - 4 * u
                lens.lookat[:] = (-0.027, -0.159, 0.151 + 0.035 * u)
            yield (
                camera.draw(data),
                {
                    "azimuth": lens.azimuth,
                    "elevation": lens.elevation,
                    "distance": lens.distance,
                    "lookat": lens.lookat.tolist(),
                },
            )
    finally:
        camera.close()


def exchange(source, exams):
    from streamrua.v05.twin.adapter import _check_cpu

    _check_cpu()
    import sapien

    from streamrua.v05.twin.feedback import read_samples, schema
    from streamrua.v05.twin.provenance import check_links
    from streamrua.v05.twin.studio import Exposure, assets

    meta = load(source / "meta.json")["info"]
    demand(
        meta["studio_meshes_sha256"] == assets() and meta["joint_feedback"] == schema(),
        "Asset mismatch",
    )
    controls = rows(source / "states.jsonl")
    poses = read_samples(source, controls)
    check_links(poses)
    studio = Exposure()
    try:
        for key, i, u in exams:
            demand(key == "transfer", "Unknown view")
            # Optical axis arcs around a fixed point in the studio.
            center = np.array([0.0, -0.085, 0.866])
            angle = np.deg2rad(25.0 - 34.0 * u)
            eye = center + np.array(
                [0.48 * np.sin(angle), 0.48 * np.cos(angle), 0.096 - 0.04 * u]
            )
            forward = center - eye
            forward /= np.linalg.norm(forward)
            left = np.cross([0, 0, 1], forward)
            left /= np.linalg.norm(left)
            pose = np.eye(4)
            pose[:3, :3] = np.column_stack([forward, left, np.cross(forward, left)])
            pose[:3, 3] = eye
            studio.film.entity.set_pose(sapien.Pose(pose))
            yield (
                studio.expose(poses[i]),
                {"eye": eye.tolist(), "center": center.tolist()},
            )
    finally:
        studio.close_env()


def make(source, frames, dest):
    dest = dest.resolve()
    demand(
        not dest.is_relative_to(source.resolve())
        and not dest.is_relative_to(frames.resolve()),
        "Preserve sources",
    )
    verify_files(source)
    info = load(frames / "exposures.json")
    scene = info["scene"]
    demand(
        scene in ("libero", "twin")
        and info["source_sha256"] == hashfile(source / "receipts.json"),
        "Wrong source",
    )
    zero = info["origin_ns"]
    stamps = [f[1] for f in info["frames"]]
    shots = []
    for name, (s, start, count, rate) in INSERTS.items():
        if scene != s:
            continue
        for src, idx, u in schedule(stamps, zero, start, count, rate):
            frame = info["frames"][idx]
            shots.append((name, src, frame[0], frame[1], u))
    render = panda if scene == "libero" else exchange
    inputs = [(k, i, u) for k, _, i, _, u in shots]
    dest.mkdir(parents=True, exist_ok=False)
    manifest = []
    for shot, (image, lens) in zip(shots, render(source, inputs), strict=True):
        key, src, i, stamp, _ = shot
        out = dest / f"{src:05d}.png"
        demand(image.size == (1920, 1080), "Expected 1080p")
        with out.open("xb") as f:
            image.convert("RGB").save(f, "PNG", compress_level=2)
        manifest.append(
            {
                "insert": key,
                "frame": src,
                "sample": i,
                "stamp_ns": stamp,
                "sha256": hashfile(out),
                "lens": lens,
            }
        )
        if len(manifest) % 25 == 1:
            print(scene, len(manifest), "/", len(shots), flush=True)
    with (dest / "lens.json").open("x", encoding="utf8") as f:
        json.dump(
            {"source": info["source_sha256"], "frames": manifest}, f, allow_nan=False
        )
    print(scene, len(manifest), "verified alternate views", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "frames", "dest"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    make(args.source, args.frames, args.dest)
