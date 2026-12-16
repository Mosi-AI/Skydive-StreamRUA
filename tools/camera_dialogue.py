"""Test the same last two messages after opposite opening orders.

Only the operator dialogue changes. Run each pair on the original visual
lettering and again with an independent shuffle. The policy never receives the
expected final object. Score each directory in another simulator after exit.
"""

from __future__ import annotations

import argparse
from contextlib import closing
import os
from pathlib import Path
import traceback

from .camera_scaling import CHECKS, TURNS


CASES = (
    ("juice", 34, "把橙汁放进篮子里。", "换成牛奶。"),
    ("milk", 34, "把牛奶放进篮子里。", "换成橙汁。"),
    ("milk", 97, "把牛奶放进篮子里。", "换成橙汁。"),
    ("juice", 97, "把橙汁放进篮子里。", "换成牛奶。"),
)


def inputs(folder, case, strategy="resolved", engine="stream", actor="9b"):
    from streamrua.camera.__main__ import options

    _, shuffle, first, second = case
    args = [
        first,
        "--vision",
        "9b",
        "--actor",
        actor,
        "--gpus",
        "4",
        "--engine",
        engine,
        "--strategy",
        strategy,
        "--clock",
        "wall",
        "--capture",
        "arrival",
        "--preempt",
        "--early-text",
        "--budget",
        "1100",
        "--review-every",
        "1200",
        "--shuffle",
        str(shuffle),
        "--root",
        str(folder),
    ]
    for step in CHECKS:
        args.extend(["--check", str(step)])
    for step, message in [(TURNS[1][0], second), *TURNS[2:]]:
        args.extend(["--turn", str(step), message])
    return options(args)


def run(root, strategy, engine, actor):
    from streamrua.camera.__main__ import launch
    from streamrua.camera.pool import Workers
    from streamrua.camera.control import Refused
    from streamrua.evidence import save

    os.environ.setdefault("STREAMRUA_GPUS", "0,1,2,3")
    root.mkdir(exist_ok=False, parents=True)
    with closing(Workers(4, 4, "9b", actor, engine, strategy)) as workers:
        save(root / "ready.json", workers.meta)
        for i, case in enumerate(CASES, 1):
            # Avoid encoding the scoring target into any input directory name.
            cfg = inputs(root / str(i), case, strategy, engine, actor)
            print("Dialogue", i, "of", len(CASES), flush=True)
            try:
                launch(cfg, workers)
            except Refused:
                traceback.print_exc()
                while workers.busy:
                    workers.collect(True)
    print("Released four replicas.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--strategy", choices=["resolved", "planned"], default="resolved"
    )
    parser.add_argument(
        "--engine", choices=["stream", "lookup", "history"], default="stream"
    )
    parser.add_argument("--actor", choices=["4b", "9b"], default="9b")
    args = parser.parse_args()
    run(args.root, args.strategy, args.engine, args.actor)


if __name__ == "__main__":
    main()
