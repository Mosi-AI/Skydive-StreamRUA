"""Execute one registered session, or inspect read-only evidence."""

from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path

from . import SCENES
from .ledger import BASE, CAP, attempt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(required=True, dest="op")
    sub.add_parser("budget")
    launch = sub.add_parser("run")
    launch.add_argument("scene", choices=SCENES)
    launch.add_argument("--serial", action="store_true")
    verify = sub.add_parser("audit")
    verify.add_argument("scene", choices=SCENES)
    verify.add_argument("directory", type=Path)
    opts = p.parse_args()
    registry = Path(os.environ.get("V05_REGISTRY", BASE.parent / "runs"))
    if opts.op == "budget":
        for scene in SCENES:
            used = [
                str(i)
                for i in range(1, CAP + 1)
                if (registry / scene / f"attempt-{i}").exists()
            ]
            print(f"{scene:<10} {len(used)}/{CAP}", " ".join(used))
        return
    if opts.op == "run":
        from .session import run

        adapter = importlib.import_module(f"streamrua.v05.{opts.scene}.adapter")
        mode = "serial" if opts.serial else "stream"
        with attempt(registry, opts.scene, {"mode": mode}) as root:
            run(root, opts.scene, adapter, mode=mode)
        print("Recorded", root)
        return
    from .audit import verify_run

    score = importlib.import_module(f"streamrua.v05.{opts.scene}.score")
    result = verify_run(opts.directory, opts.scene, score.evaluate)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
    if not result["success"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
