"""A/B the camera pipeline, using one fixed trajectory. No model is run here."""

from __future__ import annotations

import argparse
from contextlib import ExitStack, closing
import json
from pathlib import Path
from statistics import median
from math import ceil
import time

from streamrua.camera.audit import load_public, require

ORDER = ("inline", "parallel", "parallel", "inline")


def timing(data, run):
    controls = data["steps"]
    rows = run["rows"]
    require(run["mode"] in ORDER and len(rows) == len(controls), "Timing record size")
    require(
        all(
            r["rgb"] == c["rgb"] and r["step"] == c["step"]
            for r, c in zip(rows, controls, strict=True)
        ),
        "Camera pixels differ",
    )
    require(
        run["inputs"] == [e["rgb"] for e in data["events"] if e["event"] == "dispatch"],
        "Model image drift",
    )
    require(
        all(r["begin"] <= r["end"] <= r["image"] <= run["drained"] for r in rows),
        "Camera clocks",
    )
    gaps = [(b["begin"] - a["begin"]) / 1e6 for a, b in zip(rows[1:], rows[2:])]
    require(min(gaps) > 0, "Clock order")
    age = [(r["image"] - r["begin"]) / 1e6 for r in rows[1:]]

    def stats(series):
        return [
            round(float(v), 3)
            for v in (
                median(series),
                sorted(series)[ceil(0.95 * len(series)) - 1],
                max(series),
            )
        ]

    return dict(
        gaps_ms=stats(gaps),
        render_ms=stats(age),
        over_75_ms=sum(g > 75 for g in gaps),
        count=len(gaps),
        elapsed_ms=round((run["drained"] - rows[1]["begin"]) / 1e6, 3),
    )


def audit(report):
    source = load_public(report["case"])
    require(
        tuple(r["mode"] for r in report["runs"]) == ORDER,
        "Expected counterbalanced runs",
    )
    stats = [timing(source, r) for r in report["runs"]]
    require(report["results"] == stats, "Timing summary drift")
    return stats


def take(data, folder, mode):
    from streamrua.camera.plant import Plant
    from streamrua.camera.recording import Log, Views
    from streamrua.camera.sensors import catalog, regions
    from streamrua.evidence import now, pixels_sha
    from streamrua.physics import HZ
    from PIL import Image

    folder.mkdir()
    cfg = data["config"]
    targets = [e["step"] for e in data["events"] if e["event"] == "dispatch"]
    inputs = []
    origin = now()
    with ExitStack() as stack:
        sim = stack.enter_context(closing(Plant(cfg["seed"])))
        first = sim.expose()
        view = Image.fromarray(first.color)
        book = regions(first, cfg["shuffle"])
        require(book == data["regions"]["book"], "Depth regions changed")
        tiles = catalog(view, book)
        log = stack.enter_context(closing(Log(folder)))
        engine = (
            stack.enter_context(closing(Views(sim, pixels_sha(view))))
            if mode == "parallel"
            else None
        )
        ready = now()
        log.capture(
            view, dict(step=sim.step, begin_ns=ready, after_ns=ready, captured_ns=ready)
        )
        inputs.append(log.prepare(view, tiles))
        # Equal 20 Hz deadlines in both arms. Never skip a delayed physical step.
        tick = now()
        for row in data["steps"][1:]:
            begin = now()
            measured = sim.apply(row["control"]["action"])
            end = now()
            require(
                measured["eef"] == row["eef"] and measured["step"] == row["step"],
                "Physical replay",
            )
            image = engine.capture() if engine else sim.color()
            log.capture(
                image,
                dict(step=sim.step, begin_ns=begin, after_ns=end, captured_ns=now()),
            )
            if sim.step in targets:
                inputs.append(log.prepare(image, tiles))
            tick += round(1e9 / HZ)
            wait = (tick - now()) / 1e9
            if wait > 0:
                time.sleep(wait)
            tick = max(tick, now() - 2_000_000)
        for result in inputs:
            result.result()
        # Include render and video drain, exclude environment destruction.
        log.io.shutdown(wait=True)
        drained = now() - origin
    rows = [
        dict(
            step=e["step"],
            rgb=e["rgb"],
            begin=e["begin_ns"] - origin,
            end=e["after_ns"] - origin,
            image=e["render_ns"] - origin,
        )
        for e in map(json.loads, (folder / "steps.jsonl").read_text().splitlines())
    ]
    return dict(
        mode=mode,
        rows=rows,
        inputs=[f.result()["rgb"] for f in inputs],
        drained=drained,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--case", default="change")
    q = p.parse_args()
    q.folder.mkdir(exist_ok=False)
    data = load_public(q.case)
    results = []
    batch = []
    for i, mode in enumerate(ORDER):
        r = take(data, q.folder / str(i), mode)
        m = timing(data, r)
        batch.append(r)
        results.append(m)
        print(i, mode, m, flush=True)
    report = dict(case=q.case, runs=batch, results=results)
    audit(report)
    (q.folder / "rendering.json").write_text(
        json.dumps(report, separators=(",", ":")) + "\n"
    )


if __name__ == "__main__":
    main()
