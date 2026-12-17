"""Audit local recordings. Integrity and task success are separate outcomes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from streamrua.v04.audit import inspect


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("episodes", nargs="+", type=Path)
    p.add_argument(
        "--asr",
        action="store_true",
        help="Decode every original PCM packet with the installed model",
    )
    p.add_argument("--require-success", action="store_true")
    args = p.parse_args()
    ok = True
    for episode in args.episodes:
        try:
            result = inspect(episode, reprocess=args.asr)
            if args.require_success and result["rescored_success"] is not True:
                ok = False
        except Exception as exc:  # noqa: BLE001 - keep auditing independent episodes
            result = {
                "episode": episode.name,
                "integrity": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
            ok = False
        print(json.dumps(result, ensure_ascii=False), flush=True)
    return int(not ok)


if __name__ == "__main__":
    raise SystemExit(main())
