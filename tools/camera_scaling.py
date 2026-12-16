"""Matched camera dialogue with one or four real, independently warmed replicas.

Use a fresh root for each GPU count. Image-first and overlapped-text runs
alternate their order within each count. Scoring runs after the workers exit.
"""

from __future__ import annotations

import argparse
from contextlib import closing
import os
from pathlib import Path
import traceback

ORDERS = (("image", "overlap"), ("overlap", "image")) * 3
ROUTES = (("planned", "resolved"), ("resolved", "planned")) * 3
TURNS = (
    (12, "把橙汁放进篮子里。"),
    (146, "换成牛奶。"),
    (406, "先把手里的放回原处。"),
    (409, "还是把最开始要的那盒放进篮子里。"),
)


# A 75-step grid, pausing the scheduled reviews for one slot after
# each cluster of edits. Every device count sees the same eight probes.
CHECKS = (30, 105, 255, 330, 405, 555, 630, 705)


def protocol(gpus, variant, destination, schedule="fixed"):
    from streamrua.camera.__main__ import options

    args = [
        TURNS[0][1],
        "--vision",
        "9b",
        "--actor",
        "9b",
        "--strategy",
        variant if schedule == "route" else "planned",
        "--gpus",
        str(gpus),
        "--clock",
        "wall",
        "--capture",
        "arrival",
        "--preempt",
        "--budget",
        "1100",
        "--root",
        str(destination),
    ]
    if schedule == "probe":
        args.extend(["--review-every", "42", "--check", "405"])
    else:
        # Beyond the step budget, so only explicit --check marks can trigger.
        args.extend(["--review-every", "1200"])
        for step in CHECKS:
            args.extend(["--check", str(step)])
    for step, message in TURNS[1:]:
        args.extend(["--turn", str(step), message])
    if variant == "overlap" or schedule == "route":
        args.append("--early-text")
    return options(args)


def run(folder, gpus, blocks=6, schedule="fixed"):
    from streamrua.camera.__main__ import launch
    from streamrua.camera.pool import Workers
    from streamrua.camera.control import Refused
    from streamrua.evidence import save

    os.environ.setdefault("STREAMRUA_GPUS", "0,1,2,3")
    folder.mkdir(parents=True, exist_ok=False)
    orderings = (ROUTES if schedule == "route" else ORDERS)[:blocks]
    save(folder / "order.json", orderings)
    # Warm both sets of motion instructions on the exact same workers before
    # comparing plans with direct action writing from a resolved visual pair.
    warm = "paired" if schedule == "route" else "planned"
    with closing(Workers(gpus, 4, "9b", "9b", "stream", warm)) as workers:
        save(folder / "ready.json", workers.meta)
        for block, order in enumerate(orderings, 1):
            for variant in order:
                print("Running", gpus, block, variant, flush=True)
                q = protocol(gpus, variant, folder / f"{block:02d}-{variant}", schedule)
                try:
                    launch(q, workers)
                except Refused:
                    traceback.print_exc()
                    while workers.busy:
                        workers.collect(True)
    print("Released", gpus, "replicas.", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--gpus", type=int, choices=(1, 4), required=True)
    p.add_argument("--blocks", type=int, choices=range(1, 7), default=6)
    p.add_argument("--schedule", choices=("probe", "fixed", "route"), default="fixed")
    a = p.parse_args()
    run(a.folder, a.gpus, a.blocks, a.schedule)


if __name__ == "__main__":
    main()
