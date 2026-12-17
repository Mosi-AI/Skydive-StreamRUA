"""Time one paired lossless encode per archived camera query, without a simulator."""

from __future__ import annotations

import argparse
import hashlib
import io
import platform
import statistics
import time
from importlib.metadata import version
from pathlib import Path

from PIL import Image

from streamrua.bench.recorder import hashfile
from streamrua.v05 import png
from streamrua.v05.audit import demand, load, verify_files

from .timeline import write


def pillow(image, pixels):
    with io.BytesIO() as stream:
        image.save(stream, format="PNG", compress_level=1)
        return stream.getvalue()


def sub(image, pixels):
    return png.encode(image.size, pixels)


def sample(inputs):
    """The RGB bytes already needed for both digest paths are outside the timer."""
    stages = (("pillow", pillow), ("sub", sub))
    for _, fn in stages:
        fn(*inputs[0][1:])
    rows = []
    for i, (seq, image, pixels) in enumerate(inputs):
        row = {"seq": seq, "rgb": hashlib.sha256(pixels).hexdigest()}
        for name, fn in stages[:: (-1 if i % 2 else 1)]:
            cpu = time.thread_time_ns()
            before = time.perf_counter_ns()
            data = fn(image, pixels)
            ns = time.perf_counter_ns() - before
            cost = time.thread_time_ns() - cpu
            with Image.open(io.BytesIO(data), formats=("PNG",)) as rgb:
                demand(
                    rgb.mode == "RGB"
                    and rgb.size == image.size
                    and rgb.tobytes() == pixels,
                    "The encoded RGB plane changed",
                )
            row[name] = {"ns": ns, "cpu_ns": cost, "bytes": len(data)}
        rows.append(row)
    summary = {}
    for key, _ in stages:
        summary[key] = {
            "median_ms": statistics.median(r[key]["ns"] for r in rows) / 1e6,
            "median_cpu_ms": statistics.median(r[key]["cpu_ns"] for r in rows) / 1e6,
            "bytes": sum(r[key]["bytes"] for r in rows),
        }
    return {"count": len(rows), "identical_rgb": len(rows), **summary, "queries": rows}


def compare(source, destination):
    demand(
        not destination.resolve().is_relative_to(source.resolve()), "Preserve source"
    )
    demand(not destination.exists(), "Choose a fresh output path")
    verify_files(source)
    meta = load(source / "meta.json")
    inputs = []
    for path in sorted((source / "queries").glob("*/input.json")):
        doc = load(path)
        with Image.open(path.with_name("image.png")) as f:
            demand(f.mode == "RGB", "Expect RGB8")
            image = f.copy()
        pixels = image.tobytes()
        demand(hashlib.sha256(pixels).hexdigest() == doc["rgb"], "Source changed")
        inputs.append((doc["seq"], image, pixels))
    demand(inputs and all(v[0] == i + 1 for i, v in enumerate(inputs)), "Query gap")
    report = {
        "scene": meta["scene"],
        "source": hashfile(source / "receipts.json"),
        "method": "One paired encode per captured model view. Both warmed once. Alternating order. No capture, ASR, I/O or inference in the timer.",
        "python": platform.python_version(),
        "pillow_version": version("Pillow"),
        "numpy_version": version("numpy"),
        "backend": png.backend.__name__,
        "isal_version": version("isal")
        if png.backend.__name__.startswith("isal.")
        else None,
        **sample(inputs),
    }
    write(destination, report)
    print(
        report["scene"],
        report["count"],
        report["backend"],
        report["pillow"],
        report["sub"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("destination", type=Path)
    opts = p.parse_args()
    compare(opts.source, opts.destination)
