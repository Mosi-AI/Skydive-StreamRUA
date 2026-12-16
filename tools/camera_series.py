"""Same-machine timing study for a correction while carrying. Simulation only.

One 9B replica. Repeat every ordering of the three conditions. All completed
attempts, including misses, are scored after the model worker has exited.
"""

from __future__ import annotations

from contextlib import closing
from itertools import permutations
from pathlib import Path
import argparse
import os
import traceback


VARIANTS = {
    "planned": ("planned", "arrival"),
    "deferred": ("direct", "free"),
    "direct": ("direct", "arrival"),
}
BLOCKS = list(permutations(VARIANTS))
INTERRUPTIONS = [("finish", "preempt"), ("preempt", "finish")] * 3
ORDERS = {"carry": BLOCKS, "interrupt": INTERRUPTIONS}


def run(root, blocks, study="carry"):
    from streamrua.camera.__main__ import launch, options
    from streamrua.camera.pool import Workers
    from streamrua.camera.control import Refused
    from streamrua.evidence import save

    os.environ.setdefault("STREAMRUA_GPUS", "0,1,2,3")
    root.mkdir(exist_ok=False)
    order = [list(block) for block in ORDERS[study][:blocks]]
    save(root / "order.json", order)
    with closing(Workers(1, 4, "9b", "9b", "stream", "paired")) as pool:
        save(root / "ready.json", pool.meta)
        for block, labels in enumerate(order):
            for label in labels:
                interrupt = study == "interrupt"
                strategy, capture = VARIANTS["direct" if interrupt else label]
                folder = root / f"{block + 1:02d}-{label}"
                extra = ["--turn", "156", "先把手里的放回原处。"] if interrupt else []
                if label == "preempt":
                    extra.append("--preempt")
                q = options(
                    [
                        "把橙汁放进篮子里。",
                        "--turn",
                        "146",
                        "换成牛奶。",
                        "--vision",
                        "9b",
                        "--actor",
                        "9b",
                        "--strategy",
                        strategy,
                        "--clock",
                        "wall",
                        "--gpus",
                        "1",
                        "--review-every",
                        "42" if interrupt else "36",
                        "--capture",
                        capture,
                        "--root",
                        str(folder),
                        *extra,
                    ]
                )
                print("Block", block + 1, label, flush=True)
                try:
                    launch(q, pool)
                except Refused:
                    traceback.print_exc()
                    while pool.busy:
                        pool.collect(True)
    print("All workers released. Score this directory separately.", flush=True)


def main(args=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--blocks", type=int, choices=range(1, 7), default=6)
    cli.add_argument("--study", choices=ORDERS, default="carry")
    q = cli.parse_args(args)
    run(q.root, q.blocks, q.study)


if __name__ == "__main__":
    main()
