"""One offline paired pass over the head-camera observations of the single handoff."""

from __future__ import annotations

import argparse
import platform
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np
from PIL import Image

from streamrua.bench.recorder import hashfile
from streamrua.v04.robotwin.vision import describe as reference
from streamrua.v05.audit import demand, load, verify_files
from streamrua.v05.twin.vision import describe as cropped

from .timeline import write


def compare(source, destination):
    demand(
        not destination.resolve().is_relative_to(source.resolve()), "Preserve source"
    )
    demand(not destination.exists(), "Choose a fresh diagnostics path")
    verify_files(source)
    meta = load(source / "meta.json")
    demand(meta["scene"] == "twin" and meta["mode"] == "stream", "Expected a handoff")
    info = meta["info"]
    inputs = []
    for path in sorted((source / "queries").glob("*/input.json")):
        doc = load(path)
        step = doc["image_step"]
        with Image.open(path.with_name("image.png")) as im:
            rgb = np.array(im)
        depth = np.load(source / f"depth/{step}.npy", allow_pickle=False)
        rgb.setflags(write=False)
        depth.setflags(write=False)
        args = (
            rgb,
            depth,
            np.array(info["intrinsic_cv"]),
            np.array(info["extrinsic_cv"]),
            info["table_z_m"],
        )
        inputs.append((doc, args))
    demand(len(inputs) > 1, "No chronological trace")
    stages = [("full", reference), ("cropped", cropped)]
    # Prime imports, allocator and both paths without timing or changing inputs.
    for _, fn in stages:
        fn(*inputs[0][1])
    records = []
    for i, (doc, args) in enumerate(inputs):
        expected = doc["sensors"].splitlines()[1:]
        item = {
            "seq": doc["seq"],
            "step": doc["image_step"],
            "n": len(expected),
            "rgb": doc["rgb"],
        }
        for key, fn in reversed(stages) if i % 2 else stages:
            start = perf_counter_ns()
            result = fn(*args)
            item[key + "_ns"] = perf_counter_ns() - start
            demand(
                (result or ["No visible regions."]) == expected,
                f"{key} disagrees at {doc['seq']}",
            )
        records.append(item)
    stats = {}
    for key, _ in stages:
        data = np.array([r[key + "_ns"] for r in records]) / 1e6
        stats[key + "_ms"] = {
            "median": float(np.median(data)),
            "p95": float(np.percentile(data, 95)),
            "sum": float(data.sum()),
        }
    stats["median_reduction_percent"] = 100 * (
        1 - stats["cropped_ms"]["median"] / stats["full_ms"]["median"]
    )
    write(
        destination,
        {
            "source": hashfile(source / "receipts.json"),
            "scope": "One pass, two CPU implementations, alternating order. Measured RGB-D arrays to surface strings only. No renderer, policy or execution.",
            "verified": len(records),
            "threads": cv2.getNumThreads(),
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "python": platform.python_version(),
            "records": records,
            **stats,
        },
    )
    print(len(records), "identical sensor messages", stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    opts = parser.parse_args()
    compare(opts.source, opts.destination)
